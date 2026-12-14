import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
if __package__:
    from .GCMMF import GCMMF
else:
    from GCMMF import GCMMF


class OFEM(nn.Module):
    def __init__(self, in_channels, out_features=64):
        super().__init__()
        self.unify = nn.Conv2d(in_channels, out_features, 1, bias=False)
        self.enhance = nn.Sequential(
            nn.Conv2d(out_features, out_features // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_features // 4),
            nn.ReLU(),
            nn.Conv2d(out_features // 4, out_features, 3, padding=1, bias=False)
        )
        self.norm = nn.BatchNorm2d(out_features)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.unify(x)
        res = self.enhance(x)
        return self.act(self.norm(x + res))

class SFEM(nn.Module):
    def __init__(self, in_channels, out_features=64):
        super().__init__()
        self.unify = nn.Conv2d(in_channels, out_features, 1, bias=False)
        self.enhance = nn.Sequential(
            # 第一层用 5x5 平滑斑点噪声
            nn.Conv2d(out_features, out_features // 4, 5, padding=2, bias=False),
            nn.BatchNorm2d(out_features // 4),
            nn.Mish(),  # 对噪声更鲁棒
            # 第二层恢复细节
            nn.Conv2d(out_features // 4, out_features, 3, padding=1, bias=False)
        )
        self.norm = nn.BatchNorm2d(out_features)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.unify(x)
        res = self.enhance(x)
        return self.act(self.norm(x + res))


# Auxiliary convolution utilities
def autopad(kernel_size, padding=None, dilation=1):
    # Pad to 'same'
    if padding is None:
        padding = (kernel_size * dilation - dilation) // 2 if isinstance(kernel_size, int) else [((x * dilation - dilation) // 2) for x in kernel_size]  # auto-pad
    return padding

class Conv(nn.Module):
    # C_B_M
    def __init__(self, c1, c2, kernel_size=1, stride=1, padding=None, dilation=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, kernel_size, stride, autopad(kernel_size, padding, dilation), dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.Mish() if act else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


# Auxiliary attention blocks (not used in MRCCDNet.forward)
# 1.3.1 Spatial self-attention
class Scale(nn.Module):
    def __init__(self, init_value):
        super(Scale, self).__init__()
        self.scale = nn.Parameter(torch.FloatTensor([init_value]))

    def forward(self, x):
        return x * self.scale

class SpatialQKVBlock(nn.Module):
    def __init__(self, in_channels, channels):
        super(SpatialQKVBlock, self).__init__()
        self.conv_q = Conv(in_channels, channels, 1)
        self.conv_k = Conv(in_channels, channels, 1)
        self.conv_v = Conv(in_channels, channels, 1)

    def forward(self, x):
        N, C, H, W = x.shape
        x_q = self.conv_q(x).reshape(N, -1, H*W).permute(0, 2, 1).contiguous()
        x_k = self.conv_k(x).reshape(N, -1, H*W)
        x_v = self.conv_v(x).reshape(N, -1, H*W).permute(0, 2, 1).contiguous()
        return x_q, x_k, x_v

class SpatialSelfAtt(nn.Module):
    def __init__(self, in_channels, channels, out_channels):
        super(SpatialSelfAtt, self).__init__()
        self.qkv_opt = SpatialQKVBlock(in_channels, channels)
        self.qkv_sar = SpatialQKVBlock(in_channels, channels)
        self.gamma_opt = Scale(0)
        self.gamma_sar = Scale(0)
        self.project_opt = Conv(channels, out_channels, kernel_size=1)
        self.project_sar = Conv(channels, out_channels, kernel_size=1)

    def forward(self, x_opt, x_sar):
        N, C, H, W = x_opt.shape
        q_opt, k_opt, v_opt = self.qkv_opt(x_opt)
        q_sar, k_sar, v_sar = self.qkv_sar(x_sar)
        att_opt = F.softmax(torch.bmm(q_sar, k_opt), dim=-1)
        att_sar = F.softmax(torch.bmm(q_opt, k_sar), dim=-1)
        att = torch.bmm(att_opt, att_sar)
        s_opt = torch.bmm(att, v_opt).permute(0, 2, 1).contiguous().reshape(N, -1, H, W)
        s_opt = self.project_opt(s_opt)
        s_opt = x_opt + self.gamma_opt(s_opt)
        s_sar = torch.bmm(att, v_sar).permute(0, 2, 1).contiguous().reshape(N, -1, H, W)
        s_sar = self.project_sar(s_sar)
        s_sar = x_sar + self.gamma_sar(s_sar)
        return s_opt + s_sar

# 1.3.2 Channel self-attention
class ChannelQKVBlock(nn.Module):
    def __init__(self, in_channels, channels):
        super(ChannelQKVBlock, self).__init__()
        self.conv_q = Conv(in_channels, channels, 1)
        self.conv_k = Conv(in_channels, channels, 1)
        self.conv_v = Conv(in_channels, channels, 1)

    def forward(self, x):
        N, C, H, W = x.shape
        x_q = self.conv_q(x).reshape(N, -1, H*W)
        x_k = self.conv_k(x).reshape(N, -1, H*W).permute(0, 2, 1).contiguous()
        x_v = self.conv_v(x).reshape(N, -1, H*W)
        return x_q, x_k, x_v

class ChannelSelfAtt(nn.Module):
    def __init__(self, in_channels, channels, out_channels):
        super(ChannelSelfAtt, self).__init__()
        self.qkv_opt = ChannelQKVBlock(in_channels, channels)
        self.qkv_sar = ChannelQKVBlock(in_channels, channels)
        self.gamma_opt = Scale(0)
        self.gamma_sar = Scale(0)
        self.project_opt = Conv(channels, out_channels, kernel_size=1)
        self.project_sar = Conv(channels, out_channels, kernel_size=1)

    def forward(self, x_opt, x_sar):
        N, C, H, W = x_opt.shape
        q_opt, k_opt, v_opt = self.qkv_opt(x_opt)
        q_sar, k_sar, v_sar = self.qkv_sar(x_sar)
        att_opt = F.softmax(torch.bmm(q_sar, k_opt), dim=-1)
        att_sar = F.softmax(torch.bmm(q_opt, k_sar), dim=-1)
        att = torch.bmm(att_opt, att_sar)
        s_opt = torch.bmm(att, v_opt).reshape(N, -1, H, W)
        s_opt = self.project_opt(s_opt)
        s_opt = x_opt + self.gamma_opt(s_opt)
        s_sar = torch.bmm(att, v_sar).reshape(N, -1, H, W)
        s_sar = self.project_sar(s_sar)
        s_sar = x_sar + self.gamma_sar(s_sar)
        return s_opt + s_sar


# Channel attention (CA)
class CA(nn.Module):
    def __init__(self, in_channels, ratio=16):
        super(CA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // ratio, 1, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels // ratio, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool_out = self.avg_pool(x)
        max_pool_out = self.max_pool(x)
        avg_out = self.fc2(self.relu1(self.fc1(avg_pool_out)))
        max_out = self.fc2(self.relu1(self.fc1(max_pool_out)))
        out = avg_out + max_out
        return self.sigmoid(out)


# 1.5 Change detection head
class SizeChangeModule(nn.Module):
    def __init__(self):
        super(SizeChangeModule, self).__init__()
        self.conv1 = nn.Conv2d(64, 32, 3, 1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 8, 3, 1, padding=1)
        self.bn2 = nn.BatchNorm2d(8)
        self.relu2 = nn.ReLU(inplace=True)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv3 = nn.Conv2d(8, 2, 1, 1)
        self.bn3 = nn.BatchNorm2d(2)
        self.relu3 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.upsample(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        return x


_opt_backbone_instance = None
_sar_backbone_instance = None


class ExplicitResNetBackbone(nn.Module):
    def __init__(self, input_channels, weight_path):
        super().__init__()
        base_model = models.resnet50(weights=None)
        # 显式拆解每一层（这是让 thop 准确统计的关键）
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        state_dict = torch.load(weight_path, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        feat_128 = x

        # 2. 提取 64x64 特征 (对应原来的 h=4)
        x = self.maxpool(x)
        x = self.layer1(x)
        feat_64 = x

        # 3. 提取 32x32 特征 (对应原来的 h=6)
        x = self.layer2(x)
        feat_32 = x

        # 4. 提取 16x16 特征 (对应原来的 h=7)
        x = self.layer3(x)
        feat_16 = x

        return feat_128, feat_64, feat_32, feat_16


def get_opt_backbone():
    global _opt_backbone_instance
    if _opt_backbone_instance is None:
        _opt_backbone_instance = ExplicitResNetBackbone(
            input_channels=13,
            weight_path="/mnt/d/lmf/MMCD/rn50_ssl4eo-s12_ms_decur_ep100.pth"
        )
    return _opt_backbone_instance


def get_sar_backbone():
    global _sar_backbone_instance
    if _sar_backbone_instance is None:
        _sar_backbone_instance = ExplicitResNetBackbone(
            input_channels=2,
            weight_path="/mnt/d/lmf/MMCD/rn50_ssl4eo-s12_sar_decur_ep100.pth"
        )
    return _sar_backbone_instance



class MSCMF(nn.Module):
    """Multi-scale cross-modal fusion (one feature scale per instance)."""
    def __init__(self, channels=64, r=4):
        super(MSCMF, self).__init__()
        inter_channels = int(channels // r)

        # 1x1和3x3局部注意力（使用padding保持尺寸一致）
        self.local_att_x = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        self.local_att_x_3x3 = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels),
        )

        self.local_att_y = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        self.local_att_y_3x3 = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels),
        )

        # 全局注意力
        self.global_att_x = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        self.global_att_y = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        # 学习权重（可学习的参数）
        self.weight_x = nn.Parameter(torch.ones(3))
        self.weight_y = nn.Parameter(torch.ones(3))

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):
        # 处理x
        xl1 = self.local_att_x(x)
        xl3 = self.local_att_x_3x3(x)
        xg = self.global_att_x(x)

        # 处理y
        yl1 = self.local_att_y(y)
        yl3 = self.local_att_y_3x3(y)
        yg = self.global_att_y(y)

        # 加权融合（使用可学习的权重）
        x_agg = self.weight_x[0] * xl1 + self.weight_x[1] * xl3 + self.weight_x[2] * xg
        y_agg = self.weight_y[0] * yl1 + self.weight_y[1] * yl3 + self.weight_y[2] * yg

        # 组合
        xlg = x_agg + y_agg
        xi = self.sigmoid(xlg)

        # 融合两个特征
        x0 = x * xi + y * (1 - xi)
        return x0

class RCGFD(nn.Module):
    """Region-consistency-guided feature decoding."""
    def __init__(self, channel_L, channel_H):
        super(RCGFD, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=channel_H, out_channels=channel_L,
                               kernel_size=1, stride=1, padding=0)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Conv2d(in_channels=2 * channel_L, out_channels=channel_L,
                              kernel_size=1, stride=1, padding=0)
        self.BN = nn.BatchNorm2d(channel_L)
        self.relu = nn.ReLU(inplace=True)
        self.ca = CA(in_channels=channel_L, ratio=16)
        self.region_consistency = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=1, padding=2),  # 局部区域特征捕获
            nn.Conv2d(channel_L, channel_L, kernel_size=1),
            nn.Sigmoid()
        )
        # 新增：区域一致性融合系数
        self.region_factor = nn.Parameter(torch.tensor(0.5), requires_grad=True)

    def forward(self, f_low, f_high):
        """前向传播，保持原有输入输出维度"""
        # 上采样高层特征
        f_high = self.relu(self.BN(self.conv1(self.up(f_high))))
        # 特征融合
        f_cat = f_high + f_low
        # 原始通道注意力权重
        adaptive_w = self.ca(f_cat)
        # 区域一致性权重
        region_w = self.region_consistency(f_cat)
        # 动态融合两种权重
        combined_w = adaptive_w * (1 - region_w) + region_w * self.region_factor
        # 使用融合后的权重进行特征融合
        out = f_low * combined_w + f_high * (1 - combined_w)
        return out



class BoundaryAwareHead(nn.Module):
    """双线性上采样 + 轻量边界感知预测头"""
    def __init__(self, in_ch=64, out_ch=2):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, out_ch, 1)
        )
    def forward(self, x):
        # 双线性替代 nearest，避免锯齿并保留边界梯度
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        return self.head(x)

# 1.7 MRCCDNet
class MRCCDNet(nn.Module):
    def __init__(self):
        super(MRCCDNet, self).__init__()
        self.backbone_opt = get_opt_backbone()
        self.backbone_sar = get_sar_backbone()
        enc_opt_dims = [64, 256, 512, 1024]
        enc_sar_dims = [64, 256, 512, 1024]
        self.enc_opt_dims = enc_opt_dims
        self.enc_sar_dims = enc_sar_dims
        # 光学分支：全部使用 OFEM
        self.side1_rgb = OFEM(enc_opt_dims[0], out_features=64)
        self.side2_rgb = OFEM(enc_opt_dims[1], out_features=64)
        self.side3_rgb = OFEM(enc_opt_dims[2], out_features=64)
        self.side4_rgb = OFEM(enc_opt_dims[3], out_features=64)

        # SAR 分支：全部使用 SFEM
        self.side1_sar = SFEM(enc_sar_dims[0], out_features=64)
        self.side2_sar = SFEM(enc_sar_dims[1], out_features=64)
        self.side3_sar = SFEM(enc_sar_dims[2], out_features=64)
        self.side4_sar = SFEM(enc_sar_dims[3], out_features=64)
        self.fuse1 = MSCMF(64)
        self.fuse2 = MSCMF(64)
        self.fuse3 = MSCMF(64)
        self.fusion_mamba = GCMMF(dim=64, H=16, W=16, depth=1, final=True)
        self.stage_dims = [64, 64, 64, 64]
        self.cat_1 = RCGFD(channel_L=self.stage_dims[2], channel_H=self.stage_dims[3])
        self.cat_2 = RCGFD(channel_L=self.stage_dims[1], channel_H=self.stage_dims[2])
        self.cat_3 = RCGFD(channel_L=self.stage_dims[0], channel_H=self.stage_dims[1])
        # self.predict = SizeChangeModule()
        self.predict = BoundaryAwareHead(in_ch=64, out_ch=2)
    def forward(self, opt, sar):
        x1, x2, x3, x4 = self.backbone_opt(opt)
        y1, y2, y3, y4 = self.backbone_sar(sar)
        x1_side = self.side1_rgb(x1)
        x2_side = self.side2_rgb(x2)
        x3_side = self.side3_rgb(x3)
        x4_side = self.side4_rgb(x4)
        y1_side = self.side1_sar(y1)
        y2_side = self.side2_sar(y2)
        y3_side = self.side3_sar(y3)
        y4_side = self.side4_sar(y4)
        c1 = self.fuse1(x1_side, y1_side)  # 128×128, MSCMF
        c2 = self.fuse2(x2_side, y2_side)  # 64×64, MSCMF
        c3 = self.fuse3(x3_side, y3_side)  # 32×32, MSCMF
        c4 = self.fusion_mamba(x4_side, y4_side)
        F1 = self.cat_1(c3, c4)
        F2 = self.cat_2(c2, F1)
        F3 = self.cat_3(c1, F2)
        out = self.predict(F3)
        return out



# Backward-compatible class aliases for existing scripts and imports.
MMCD = MRCCDNet
FEM_Opt = OFEM
FEM_SAR = SFEM
iAFF = MSCMF
AUM_RegionConsistency = RCGFD

# 测试代码
if __name__ == '__main__':
    # 创建模型
    model = MRCCDNet().cuda()
    model.eval()
    # 测试输入
    opt = torch.randn(1, 13, 256, 256).cuda()  # 13通道光学输入
    sar = torch.randn(1, 2, 256, 256).cuda()  # 2通道SAR输入
    # 前向传播
    output = model(opt, sar)
    print(f"Output shape: {output.shape}")

    # 计算FLOPs和参数
    from thop import profile

    flops, params = profile(model, inputs=(opt, sar))
    print(f"FLOPs: {flops / 1e9:.2f}G, Params: {params / 1e6:.2f}M")

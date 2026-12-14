import math
import torch
import numpy as np
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F
if __package__:
    from .mamba_simple import SS2D
else:
    from mamba_simple import SS2D
from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn


class SMSEB(nn.Module):
    def __init__(self, dim, H, W, drop_path=0.1):
        super().__init__()
        self.norm = RMSNorm(dim, eps=1e-6)
        self.block = SS2D(dim, expand=4, d_state=32, bimamba_type='v6',
                          if_devide_out=True, use_norm=True, input_h=H, input_w=W,
                          use_fast_path=True)
        # 高频增强支路
        self.local_enhance = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1, groups=dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, 3, padding=2, groups=dim, dilation=2)
        )
        self.drop_path = nn.Identity() if drop_path == 0.0 else nn.Dropout(drop_path)

    def forward(self, input):
        x = self.norm(input)
        global_out = self.block(x)
        local_out = self.local_enhance(x.transpose(1,2)).transpose(1,2)
        return self.drop_path(global_out * 0.7+ local_out * 0.3) + input
        # return self.drop_path(global_out * 0.5+ local_out * 0.5) + input
        # return self.drop_path(global_out * 0.3+ local_out * 0.7) + input
        # return self.drop_path(global_out * 0+ local_out * 1) + input
        # return self.drop_path(global_out * 1+ local_out * 0) + input

class CMIB(nn.Module):
    def __init__(self, dim, H, W):
        super().__init__()
        self.norm0 = nn.LayerNorm(dim)
        self.norm1 = nn.LayerNorm(dim)

        # 【修复1】输入通道改为 2*dim，匹配 concat 后的特征维度
        # 【优化】使用 depthwise conv 减少参数量，输出双模态权重
        self.cmr = nn.Sequential(
            nn.Conv1d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2),
            nn.GELU(),
            nn.Conv1d(dim * 2, dim * 2, 1),
        )
        self.cmr_norm = nn.LayerNorm(dim)

        # SS2D 全局融合
        self.block = SS2D(dim, expand=2, d_state=32, bimamba_type='v7',
                           if_devide_out=True, use_norm=True, input_h=H, input_w=W,
                           use_fast_path=True)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, input0, input1):
        skip0, skip1 = input0, input1
        x0, x1 = self.norm0(input0), self.norm1(input1)

        # 1. 跨模态重标定
        cat_feat = torch.cat([x0, x1], dim=-1).transpose(1, 2)  # [B, 2C, L]
        w = self.cmr(cat_feat)  # [B, 2C, L]
        w0, w1 = torch.chunk(w, 2, dim=1)  # 各 [B, C, L]

        # 【修复2】在模态维度做 softmax，确保 w0 + w1 = 1
        w_stack = torch.stack([w0, w1], dim=2)  # [B, C, 2, L]
        w_stack = F.softmax(w_stack, dim=2)
        w0, w1 = w_stack[:, :, 0, :], w_stack[:, :, 1, :]  # 各 [B, C, L]

        # 动态特征对齐 (需转回 [B, L, C] 进行逐元素乘)
        x0_aligned = (x0 * w0.transpose(1, 2)) + (x1 * w1.transpose(1, 2))

        # 2. SS2D 全局融合
        output = self.block(x0_aligned, extra_emb=x1)
        output = self.out_proj(self.cmr_norm(output))

        return output + skip0 + skip1


class GCMMF(nn.Module):
    def __init__(self, dim, H, W, depth=1, final=False):
        super().__init__()
        self.final = final
        self.spa_mamba_layers = nn.ModuleList([])
        self.spe_mamba_layers = nn.ModuleList([])
        for _ in range(depth):
            self.spa_mamba_layers.append(SMSEB(dim, H, W))
            self.spe_mamba_layers.append(SMSEB(dim, H, W))

        self.spa_cross_mamba = CMIB(dim, H, W)
        self.spe_cross_mamba = CMIB(dim, H, W)
        self.out_proj = nn.Linear(dim, dim)
        # ✅ 已删除 var_spa, var_spe, alpha, unc_joint 等不确定性相关组件

    def forward(self, pan, ms):
        b, c, h, w = pan.shape
        pan = rearrange(pan, 'b c h w -> b (h w) c', h=h, w=w)
        ms = rearrange(ms, 'b c h w -> b (h w) c', h=h, w=w)

        for spa_layer, spe_layer in zip(self.spa_mamba_layers, self.spe_mamba_layers):
            pan = spa_layer(pan)
            ms = spe_layer(ms)

        spa_fusion = self.spa_cross_mamba(pan, ms)
        spe_fusion = self.spe_cross_mamba(ms, pan)

        # ✅ 恢复稳定可靠的硬平均融合（与代码1基线一致）
        fusion = self.out_proj((spa_fusion + spe_fusion) / 2)

        pan = rearrange(pan, 'b (h w) c -> b c h w', h=h, w=w)
        ms = rearrange(ms, 'b (h w) c -> b c h w', h=h, w=w)
        output = rearrange(fusion, 'b (h w) c -> b c h w', h=h, w=w)

        # ✅ 统一返回单张量，无需解包
        if self.final:
            return output
        else:
            return (pan + output) / 2, (ms + output) / 2

# Backward-compatible class aliases for existing scripts and imports.
SingleMambaBlock = SMSEB
CrossMambaBlock = CMIB
FusionMamba = GCMMF


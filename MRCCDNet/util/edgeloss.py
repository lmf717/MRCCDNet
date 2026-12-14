import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

class bce_with_logit(nn.Module):
    def __init__(self):
        super(bce_with_logit, self).__init__()

    def forward(self, predict, target):
        predict = predict.float()
        target = target.float()
        weight = torch.zeros_like(target)
        weight = torch.fill_(weight, 0.4)
        weight[target>0] = 0.6
        return F.binary_cross_entropy(predict, target, weight=weight)

class Balanced_CE(nn.Module):
    def __init__(self):
        super(Balanced_CE, self).__init__()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def _get_balanced_cross_entropy(self, x):
        count_neg = torch.sum(1. - x)
        count_pos = torch.sum(x)
        beta = count_neg / (count_pos + count_neg)
        pos_weight = beta / (1 - beta)
        cost = nn.BCEWithLogitsLoss(reduction='mean', reduce=True, pos_weight=pos_weight)
        return cost, 1 - beta

    def forward(self, input, target):
        loss = 0
        input = input.float()
        target = target.float()
        if target.sum() > 0.0:
            crition_seg, beta_seg = self._get_balanced_cross_entropy(target)
            loss = loss + crition_seg(input, target)
        else:
            loss = loss + self.bce_loss(input, target)

        return loss
# ====================================weighted bce+laplace edge loss======================
def _cross_entropy(logits, labels):
    return torch.mean((1 - labels) * logits + torch.log(1 + torch.exp(-logits)))

def _weighted_cross_entropy(logits, labels, alpha=0.5):
    count_neg = torch.sum(1. - labels)
    count_pos = torch.sum(labels)
    beta = count_neg / (count_neg + count_pos)
    pos_weight = beta / (1 - beta)
    # alpha=pos_weight

    return torch.mean((1 - alpha) * ((1 - labels) * logits + torch.log(1 + torch.exp(-logits))) + (
                2 * alpha - 1) * labels * torch.log(1 + torch.exp(-logits)))


class EdgeHoldLoss(nn.Module):
    def __init__(self):
        super().__init__()
        laplace = torch.FloatTensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]).view([1, 1, 3, 3])
        self.laplace = nn.Parameter(data=laplace,requires_grad=False) # requires_grad=False（default=True）导致该卷积核不可训练，直接定义提取边缘特征了   含义是将一个固定不可训练的tensor转换成可以训练的类型parameter

    def torchLaplace(self, x):
        edge = F.conv2d(x, self.laplace.cuda(), padding=1)  # out = F.conv2d(x, w, b, stride=1, padding=1)
        edge = torch.abs(torch.tanh(edge))
        return edge

    def forward(self, y_pred, y_true, mode=None):
        # y_pred = nn.Sigmoid()(y_pred)
        y_true_edge = self.torchLaplace(y_true)
        y_pred_edge = self.torchLaplace(y_pred)
        edge_loss = _cross_entropy(y_pred_edge, y_true_edge)

        # seg_loss = _weighted_cross_entropy(y_pred,y_true)

        return edge_loss

class bce_edge_loss(nn.Module):
    def __init__(self, batch=True, use_edge=False, use_wiou=False):
        super(bce_edge_loss, self).__init__()
        self.batch = batch
        # self.bce_loss = nn.BCELoss()
        # self.bce_loss = WeightedBCE(weights=[0.4,0.6])
        self.bce_loss = bce_with_logit()
        self.use_edge = use_edge
        self.use_wiou = use_wiou
        self.weight = 2.0
        self.edge_loss = EdgeHoldLoss()

    def soft_dice_coeff(self, y_true, y_pred):
        smooth = 1.0  # may change
        if self.batch:
            i = torch.sum(y_true)  # 对二维或多维矩阵的所有元素求和
            j = self.weight * torch.sum(y_pred)
            intersection = torch.sum(y_true * y_pred)
        else:
            i = y_true.sum(1).sum(1).sum(1)  # only for batch=1
            j = y_pred.sum(1).sum(1).sum(1)
            intersection = (y_true * y_pred).sum(1).sum(1).sum(1)
        score = (2. * intersection + smooth) / (i + j + smooth)
        # score = (intersection + smooth) / (i + j - intersection + smooth)#iou
        return score.mean()

    def _iou(self, pred, target, size_average=True):

        b = pred.shape[0]
        IoU = 0.0
        for i in range(0, b):
            # compute the IoU of the foreground
            Iand1 = torch.sum(target[i, :, :, :] * pred[i, :, :, :])
            Ior1 = torch.sum(target[i, :, :, :]) + torch.sum(pred[i, :, :, :]) - Iand1
            IoU1 = Iand1 / Ior1

            # IoU loss is (1-IoU1)
            IoU = IoU + (1 - IoU1)

        return IoU / b

    def weighted_iou(self, pred, target, size_average=True):
        '''
        If the number of object pixels in a batch is low,
        a misclassification of the objects by a few pixels causes a large IoU loss. Thus,
        the conventional IoU loss is multiplied by the ratio of the union area
        ref:Domain Adaptive Transfer Attack-Based Segmentation Networks for Building Extraction From Aerial Images
        :param pred:
        :param target:
        :param size_average:
        :return:
        '''
        b = pred.shape[0]
        pix_Num = pred.shape[1] * pred.shape[2] * pred.shape[3]

        IoU = 0.0
        for i in range(0, b):
            # compute the IoU of the foreground
            Iand1 = torch.sum(target[i, :, :, :] * pred[i, :, :, :])
            Ior1 = torch.sum(target[i, :, :, :]) + torch.sum(pred[i, :, :, :]) - Iand1
            # IoU1 = Iand1 / Ior1
            IoU += (Ior1 - Iand1) / pix_Num

            # IoU loss is (1-IoU1)
            # IoU = IoU + (1 - IoU1)

        return IoU / b

    def soft_dice_loss(self, y_true, y_pred):
        loss = 1 - self.soft_dice_coeff(y_true, y_pred)
        return loss

    def forward(self, y_pred, y_true):
        a = self.bce_loss(y_pred, y_true.float())  # 0.7775
        # b = self._iou(y_pred, y_true)#0.9289
        b = self.weighted_iou(y_pred, y_true)

        # d=self.boundary_loss(y_pred,y_true)#1
        d = self.edge_loss(y_pred, y_true.float())  # 0.8*(a+b+c)+0.2*d
        if self.use_edge:
            return a + b + d
            # return a + d
        # elif self.use_wiou:
        #     return b
        return a

# criterion = bce_edge_loss(batch=True, use_edge=True)
# input = torch.sigmoid(torch.randn([1,1,256,256])).cuda()
# target = torch.ones([1,1,256,256]).cuda()
# loss = criterion(input, target)
# print(loss)


from __future__ import print_function, division

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Variable
import sys

class bce_with_logit(nn.Module):
    def __init__(self, weight=0.5):
        super(bce_with_logit, self).__init__()
        self.weight = weight

    def forward(self, predict, target):
        predict = predict.float()
        target = target.float()
        weight = torch.zeros_like(target)
        weight = torch.fill_(weight, self.weight)
        weight[target>0] = (1 - self.weight)
        return F.binary_cross_entropy(predict, target, weight=weight)


# class EdgeHoldLoss(nn.Module):
#     def __init__(self):
#         super().__init__()
#         laplace = torch.FloatTensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]).view([1, 1, 3, 3])
#         self.laplace = nn.Parameter(data=laplace,requires_grad=False) # requires_grad=False（default=True）导致该卷积核不可训练，直接定义提取边缘特征了   含义是将一个固定不可训练的tensor转换成可以训练的类型parameter
#
#     def torchLaplace(self, x):
#         edge = F.conv2d(x, self.laplace.cuda(), padding=1)  # out = F.conv2d(x, w, b, stride=1, padding=1)
#         edge = torch.abs(torch.tanh(edge))
#         return edge
#
#     def forward(self, y_pred, y_true, mode=None):
#         # y_pred = nn.Sigmoid()(y_pred)
#         y_true_edge = self.torchLaplace(y_true)
#         y_pred_edge = self.torchLaplace(y_pred)
#         edge_loss = _cross_entropy(y_pred_edge, y_true_edge)
#
#         # seg_loss = _weighted_cross_entropy(y_pred,y_true)
#
#         return edge_loss

class edge_GHM_Loss(nn.Module):
    def __init__(self, bins, alpha, gamma, weight=[0.5,0.5]):
        super(edge_GHM_Loss, self).__init__()
        self._bins = bins
        self._alpha = alpha
        self._last_bin_count = None
        self.weight = weight
        self.gamma = gamma

        laplace = torch.FloatTensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]).view([1, 1, 3, 3])
        self.laplace = nn.Parameter(data=laplace,
                                    requires_grad=False)  # requires_grad=False（default=True）导致该卷积核不可训练，直接定义提取边缘特征了   含义是将一个固定不可训练的tensor转换成可以训练的类型parameter

    def _g2bin(self, g):
        return torch.floor(g * (self._bins - 0.0001)).long()

    def _custom_loss(self, x, target, weight):
        return F.binary_cross_entropy(x, target, weight=weight)

    def _custom_loss_grad(self, x, target):
        return x.detach() - target

    def torchLaplace(self, x):
        edge = F.conv2d(x, self.laplace.cuda(), padding=1)  # out = F.conv2d(x, w, b, stride=1, padding=1)
        edge = torch.abs(torch.tanh(edge))
        return edge

    def bce_loss(self, predict, target):
        predict = predict.float()
        target = target.float()
        weight = torch.zeros_like(target)
        weight = torch.fill_(weight, self.weight[0])
        weight[target>0] = (1 - self.weight[1])
        return F.binary_cross_entropy(predict, target, weight=weight)

    def ghm_loss(self, x, target):
        N = (x.size(0) * x.size(1))

        target = self.torchLaplace(target.float())
        x = self.torchLaplace(x.float())

        g = torch.abs(self._custom_loss_grad(x, target)).detach()

        bin_idx = self._g2bin(g)

        bin_count = torch.zeros((self._bins))

        for i in range(self._bins):
            bin_count[i] = (bin_idx == i).sum().item()

        if self._last_bin_count is None:
            self._last_bin_count = bin_count
        else:
            bin_count = self._alpha * self._last_bin_count + (1 - self._alpha) * bin_count
            self._last_bin_count = bin_count

        nonempty_bins = (bin_count > 0).sum().item()

        gd = bin_count * nonempty_bins
        gd = torch.clamp(gd, min=0.0001)
        beta = N / gd
        weight = beta[bin_idx]
        return F.binary_cross_entropy(x, target, weight=weight.cuda())

    def forward(self, input, target):
        bce_loss = self.bce_loss(input, target)
        edge_ghm_loss = self.ghm_loss(input, target)
        return bce_loss + self.gamma * edge_ghm_loss


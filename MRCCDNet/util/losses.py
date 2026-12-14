from __future__ import print_function, division

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Variable
from util.snunetloss import FocalLoss

try:
    from itertools import ifilterfalse
except ImportError:
    from itertools import filterfalse as ifilterfalse


dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
#     α*dice+β*ce
# def Bce_DiceLoss(logits, true, dice_weight=0.5, bce_weight=0.5, ignore_index=255):
# def Bce_DiceLoss(logits, true, dice_weight=1, bce_weight=0, ignore_index=255):
# def Bce_DiceLoss(logits, true, dice_weight=0, bce_weight=1, ignore_index=255):
# def Bce_DiceLoss(logits, true, dice_weight=0.5, bce_weight=1, ignore_index=255):
def Bce_DiceLoss(logits, true, dice_weight=1, bce_weight=0.5, ignore_index=255):


    """
    结合 Dice Loss 和 Binary Cross Entropy Loss 的损失函数。
    Args:
        logits: 模型的原始输出或logits，形状为[B, C, H, W]。
        true: 真实标签，形状为[B, 1, H, W]。
        dice_weight: Dice Loss 的权重。
        bce_weight: Binary Cross Entropy Loss 的权重。
        ignore_index: BCE Loss 中要忽略的索引。

    Returns:
        loss: 结合了 Dice Loss 和 Binary Cross Entropy Loss 的总损失。
    """
    # 计算 Dice Loss
    dice = dice_loss(logits, true)
    # 计算 Binary Cross Entropy Loss
    bce = cross_entropy(logits, true.squeeze(1), ignore_index=ignore_index)
    # 结合两种损失
    loss = dice_weight * dice + bce_weight * bce
    return loss

def dice_loss(logits, true):
    """计算Sørensen–Dice损失。
    注意，PyTorch优化器会最小化损失。在这种情况下，我们希望最大化Dice损失，因此返回负的Dice损失。
    Args:
        true: 形状为[B, 1, H, W]的张量。
        logits: 形状为[B, C, H, W]的张量。对应模型的原始输出或logits。
        eps: 添加到分母以提高数值稳定性。
    Returns:
        dice_loss: Sørensen–Dice损失。
    """
    smooth = 1e-5
    num_classes = logits.shape[1]
    true = true.long()

    device = logits.device  # 获取logits张量的设备

    if num_classes == 1:
        true_1_hot = torch.eye(num_classes + 1, device=device)[true.squeeze(1)]
        true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
        true_1_hot_f = true_1_hot[:, 0:1, :, :]
        true_1_hot_s = true_1_hot[:, 1:2, :, :]
        true_1_hot = torch.cat([true_1_hot_s, true_1_hot_f], dim=1)
        pos_prob = torch.sigmoid(logits)
        neg_prob = 1 - pos_prob
        probas = torch.cat([pos_prob, neg_prob], dim=1)
    else:
        true_1_hot = torch.eye(num_classes, device=device)[true.squeeze(1)]
        true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
        probas = F.softmax(logits, dim=1)
    true_1_hot = true_1_hot.type(logits.type())
    dims = (0,) + tuple(range(2, true.ndimension()))
    intersection = torch.sum(probas * true_1_hot, dims)
    cardinality = torch.sum(probas + true_1_hot, dims)
    dice_loss = ((2. * intersection + smooth) / (cardinality + smooth)).mean()
    return (1 - dice_loss)

def cross_entropy(input, target, reduction='mean', ignore_index=255):
    """
    logSoftmax_with_loss
    :param input: torch.Tensor, N*C*H*W
    :param target: torch.Tensor, N*1*H*W,/ N*H*W
    :param weight: torch.Tensor, C
    :return: torch.Tensor [0]
    """
    target = target.long()
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear', align_corners=True)
    weight = torch.tensor([1., 1.5]).to(dev)
    return F.cross_entropy(input=input, target=target, weight=weight,
                           ignore_index=ignore_index, reduction=reduction)


class BCEFocalLoss(torch.nn.Module):
    def __init__(self, gamma=2, alpha=0.25, reduction='mean'):
        super(BCEFocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    def forward(self, predict, target):
        pt = torch.sigmoid(predict) # sigmoide获取概率
        #在原始ce上增加动态权重因子，注意alpha的写法，下面多类时不能这样使用
        loss = - self.alpha * (1 - pt) ** self.gamma * target * torch.log(pt) \
               - (1 - self.alpha) * pt ** self.gamma * (1 - target) * torch.log(1 - pt)
        if self.reduction == 'mean':
            loss = torch.mean(loss)
        elif self.reduction == 'sum':
            loss = torch.sum(loss)
        return loss



































def binary_cross_entropy(input, target):
    """
    logSoftmax_with_loss
    :param input: torch.Tensor, N*C*H*W
    :param target: torch.Tensor, N*1*H*W,/ N*H*W
    :param weight: torch.Tensor, C
    :return: torch.Tensor [0]
    """
    target = target.float()
    # if target.dim() == 4:
    #     target = torch.squeeze(target, dim=1)
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear', align_corners=True)
    # weight = torch.tensor([1., 1.3]).to(dev)
    return F.binary_cross_entropy(input=input, target=target, weight=None)

class WeightedBCE(nn.Module):
    def __init__(self, weights=[0.4,0.6]):
        super(WeightedBCE, self).__init__()
        self.weights = weights

    def forward(self, pred, label):
        pred = pred.view(-1).float()
        label = label.view(-1).float()
        assert (pred.shape==label.shape)
        loss = F.binary_cross_entropy(pred, label)
        pos = (label > 0.5).float()
        neg = (label < 0.5).float()
        pos_weight = pos.sum().item() + 1e-12
        neg_weight = neg.sum().item() + 1e-12
        loss = (self.weights[0] * pos * loss / pos_weight + self.weights[1] * neg * loss / neg_weight).sum()
        return loss

class WeightedDiceLoss(nn.Module):
    def __init__(self, weights=[0.5, 0.5]): # W_pos=0.8, W_neg=0.2
        super(WeightedDiceLoss, self).__init__()
        self.weights = weights

    def forward(self, logit, truth, smooth=1e-5):
        batch_size = len(logit)
        logit = logit.view(batch_size,-1)
        truth = truth.view(batch_size,-1)
        assert(logit.shape==truth.shape)
        p = logit.view(batch_size,-1)
        t = truth.view(batch_size,-1)
        w = truth.detach()
        w = w*(self.weights[1]-self.weights[0])+self.weights[0]
        # p = w*(p*2-1)  #convert to [0,1] --> [-1, 1]
        # t = w*(t*2-1)
        p = w*(p)
        t = w*(t)
        intersection = (p * t).sum(-1)
        union =  (p * p).sum(-1) + (t * t).sum(-1)
        dice  = 1 - (2*intersection + smooth) / (union +smooth)
        # print "------",dice.data

        loss = dice.mean()
        return loss

class BceAndDiceLoss(nn.Module):
    def __init__(self, alpha=1):
        super(BceAndDiceLoss, self).__init__()
        self.BCE_loss = WeightedBCE(weights=[0.5, 0.5])
        self.Dice_loss = WeightedDiceLoss(weights=[0.5, 0.5])
        self.alpha = alpha

    def forward(self, inputs, targets):
        dice = self.Dice_loss(inputs, targets)
        bce = self.BCE_loss(inputs, targets.float())
        dice_BCE_loss = bce + self.alpha * dice

        return dice_BCE_loss

def DSIFN_loss(input,target):
    bce_loss = binary_cross_entropy(input, target)

    smooth = 0.0001
    iflat = input.view(-1)
    tflat = target.view(-1)
    intersection = (iflat * tflat).sum()
    dic_loss = 1 - ((2. * intersection + smooth)/(iflat.sum() + tflat.sum() + smooth))

    return bce_loss + 0.5*dic_loss

def hybrid_loss(predictions, target):
    # loss = 0
    focal = FocalLoss(gamma=0, alpha=None)
    target = target.long()
    # for prediction in predictions:

    bce = focal(predictions, target)
    dice = dice_loss(predictions, target)
    loss = bce + 0.5 * dice
    return loss

def ceanddiceloss(predictions, target):
    target = target.long()
    ce = cross_entropy(predictions, target)
    dice = dice_loss(predictions, target)
    return ce + 0.5*dice

class bceanddiceloss(nn.Module):
    def __init__(self, alpha):
        super(bceanddiceloss, self).__init__()
        self.alpha = alpha
        self.bce_loss = nn.BCELoss()
    def forward(self, predictions, target):
        bce = self.bce_loss(predictions, target)
        dice = dice_loss(predictions, target.long())
        return bce + self.alpha * dice

class bce_with_logit(nn.Module):
    def __init__(self, weight=[0.5, 0.5]):
        super(bce_with_logit, self).__init__()
        self.weight = weight

    def forward(self, predict, target):
        predict = predict.float()
        target = target.float()
        weight = torch.zeros_like(target)
        weight = torch.fill_(weight, self.weight[0])
        weight[target>0] = self.weight[1]
        return F.binary_cross_entropy(predict, target, weight=weight)

class GHM_Loss(nn.Module):
    def __init__(self, bins, alpha):
        super(GHM_Loss, self).__init__()
        self._bins = bins
        self._alpha = alpha
        self._last_bin_count = None

    def _g2bin(self, g):
        return torch.floor(g * (self._bins - 0.0001)).long()

    def _custom_loss(self, x, target, weight):
        return F.binary_cross_entropy(x, target, weight=weight)

    def _custom_loss_grad(self, x, target):
        return x.detach() - target

    def forward(self, x, target):
        g = torch.abs(self._custom_loss_grad(x, target)).detach()

        bin_idx = self._g2bin(g)

        bin_count = torch.zeros((self._bins))

        for i in range(self._bins):
            bin_count[i] = (bin_idx == i).sum().item()

        N = (x.size(0) * x.size(1))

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
        return F.binary_cross_entropy(x.float(), target.float(), weight=weight.cuda())
        # return beta[bin_idx]

# lovasz_softmax
def lovasz_grad(gt_sorted):
    """
    Computes gradient of the Lovasz extension w.r.t sorted errors
    See Alg. 1 in paper
    """
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1. - intersection / union
    if p > 1: # cover 1-pixel case
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard

def iou_binary(preds, labels, EMPTY=1., ignore=None, per_image=True):
    """
    IoU for foreground class
    binary: 1 foreground, 0 background
    """
    if not per_image:
        preds, labels = (preds,), (labels,)
    ious = []
    for pred, label in zip(preds, labels):
        intersection = ((label == 1) & (pred == 1)).sum()
        union = ((label == 1) | ((pred == 1) & (label != ignore))).sum()
        if not union:
            iou = EMPTY
        else:
            iou = float(intersection) / float(union)
        ious.append(iou)
    iou = mean(ious)    # mean accross images if per_image
    return 100 * iou

def iou(preds, labels, C, EMPTY=1., ignore=None, per_image=False):
    """
    Array of IoU for each (non ignored) class
    """
    if not per_image:
        preds, labels = (preds,), (labels,)
    ious = []
    for pred, label in zip(preds, labels):
        iou = []
        for i in range(C):
            if i != ignore: # The ignored label is sometimes among predicted classes (ENet - CityScapes)
                intersection = ((label == i) & (pred == i)).sum()
                union = ((label == i) | ((pred == i) & (label != ignore))).sum()
                if not union:
                    iou.append(EMPTY)
                else:
                    iou.append(float(intersection) / float(union))
        ious.append(iou)
    ious = [mean(iou) for iou in zip(*ious)] # mean accross images if per_image
    return 100 * np.array(ious)

def mean(l, ignore_nan=False, empty=0):
    """
    nanmean compatible with generators.
    """
    l = iter(l)
    if ignore_nan:
        l = ifilterfalse(isnan, l)
    try:
        n = 1
        acc = next(l)
    except StopIteration:
        if empty == 'raise':
            raise ValueError('Empty mean')
        return empty
    for n, v in enumerate(l, 2):
        acc += v
    if n == 1:
        return acc
    return acc / n

# binary losses
def flatten_binary_scores(scores, labels, ignore=None):
    """
    Flattens predictions in the batch (binary case)
    Remove labels equal to 'ignore'
    """
    scores = scores.view(-1)
    labels = labels.view(-1)
    if ignore is None:
        return scores, labels
    valid = (labels != ignore)
    vscores = scores[valid]
    vlabels = labels[valid]
    return vscores, vlabels

def lovasz_hinge_flat(logits, labels):
    """
    Binary Lovasz hinge loss
      logits: [P] Variable, logits at each prediction (between -\infty and +\infty)
      labels: [P] Tensor, binary ground truth labels (0 or 1)
      ignore: label to ignore
    """
    if len(labels) == 0:
        # only void pixels, the gradients should be 0
        return logits.sum() * 0.
    signs = 2. * labels.float() - 1.
    errors = (1. - logits * Variable(signs))
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    perm = perm.data
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    loss = torch.dot(F.relu(errors_sorted), Variable(grad))
    return loss

def lovasz_hinge(logits, labels, per_image=True, ignore=None):
    """
    Binary Lovasz hinge loss
      logits: [B, H, W] Variable, logits at each pixel (between -\infty and +\infty)
      labels: [B, H, W] Tensor, binary ground truth masks (0 or 1)
      per_image: compute the loss per image instead of per batch
      ignore: void class id
    """
    if per_image:
        loss = mean(lovasz_hinge_flat(*flatten_binary_scores(log.unsqueeze(0), lab.unsqueeze(0), ignore))
                          for log, lab in zip(logits, labels))
    else:
        loss = lovasz_hinge_flat(*flatten_binary_scores(logits, labels, ignore))
    return loss

def bce_lovasz_loss(inputs, targets):
    bce_loss = binary_cross_entropy(inputs, targets)
    lovasz_loss = lovasz_hinge(inputs, targets)
    return bce_loss + lovasz_loss

# input = torch.sigmoid(torch.randn([1,1,256,256]))
# target = torch.ones([1,1,256,256])
# loss = bce_lovasz_loss(input, target)
# print(loss)

class STANet_BCL(nn.Module):
    """
    batch-balanced contrastive loss
    no-change，1
    change，-1
    """

    def __init__(self, margin=2.0):
        super(STANet_BCL, self).__init__()
        self.margin = margin

    def forward(self, distance, label):
        label[label==255] = 1
        mask = (label != 255).float()
        distance = distance * mask
        pos_num = torch.sum((label==1).float())+0.0001
        neg_num = torch.sum((label==-1).float())+0.0001

        loss_1 = torch.sum((1+label) / 2 * torch.pow(distance, 2)) /pos_num
        loss_2 = torch.sum((1-label) / 2 * mask *
            torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        ) / neg_num
        loss = loss_1 + loss_2
        return loss



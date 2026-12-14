import torch
import torch.utils.data
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF



def dice_loss(logits, true, eps=1e-7):
    """Computes the Sørensen–Dice loss.
    Note that PyTorch optimizers minimize a loss. In this
    case, we would like to maximize the dice loss so we
    return the negated dice loss.
    Args:
        true: a tensor of shape [B, 1, H, W].
        logits: a tensor of shape [B, C, H, W]. Corresponds to
            the raw output or logits of the model.
        eps: added to the denominator for numerical stability.
    Returns:
        dice_loss: the Sørensen–Dice loss.
    """
    num_classes = logits.shape[1]
    if num_classes == 1:
        true_1_hot = torch.eye(num_classes + 1)[true.squeeze(1)]
        true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
        true_1_hot_f = true_1_hot[:, 0:1, :, :]
        true_1_hot_s = true_1_hot[:, 1:2, :, :]
        true_1_hot = torch.cat([true_1_hot_s, true_1_hot_f], dim=1)
        pos_prob = torch.sigmoid(logits)
        neg_prob = 1 - pos_prob
        probas = torch.cat([pos_prob, neg_prob], dim=1)
    else:
        true_1_hot = torch.eye(num_classes)[true.squeeze(1)]
        true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
        probas = F.softmax(logits, dim=1)
    true_1_hot = true_1_hot.type(logits.type())
    dims = (0,) + tuple(range(2, true.ndimension()))
    intersection = torch.sum(probas * true_1_hot, dims)
    cardinality = torch.sum(probas + true_1_hot, dims)
    dice_loss = (2. * intersection / (cardinality + eps)).mean()
    dice_loss1 = ((2. * intersection + 0.0001) / (cardinality + 0.0001)).mean()
    return (1 - dice_loss), (1 - dice_loss1)

true = Image.open('D:/LEVIR-CD/train/label/456.png')
true = np.array(true)
true = TF.to_tensor(true).long().unsqueeze(1)
# true_1_hot = torch.eye(2)[true.squeeze(1)].permute(0,3,1,2)
# pred = F.softmax(torch.randn([1,2,256,256]), dim=1)
# dims = (0,) + tuple(range(2, true.ndimension()))
# intersection = torch.sum(pred * true_1_hot, dims)
# print((pred + true_1_hot).shape)
pred = torch.randn([1,2,256,256])
loss, loss1 = dice_loss(pred, true)
print(loss, loss1)

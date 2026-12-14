import logging
import torch
import torch.utils.data
import torch.nn as nn
import numpy as np
from util.losses import WeightedBCE, WeightedDiceLoss, BceAndDiceLoss, cross_entropy, DSIFN_loss, hybrid_loss, \
    ceanddiceloss, bceanddiceloss, binary_cross_entropy, bce_with_logit, GHM_Loss, bce_lovasz_loss, STANet_BCL, \
    Bce_DiceLoss, dice_loss
from util.edgeloss import bce_edge_loss, Balanced_CE
from util.edge_GHM_Loss import edge_GHM_Loss

from torchvision.transforms import functional as TF
from PIL import Image

from util.snunetloss import FocalLoss

logging.basicConfig(level=logging.INFO)

# def get_loaders(opt):
#     logging.info('STARTING Dataset Creation')
#
#     train_dataset = dataloader.CDDataset(opt.dataset_dir, split='train', split_='train', img_size=opt.image_size, is_train=True)
#     val_dataset = dataloader.CDDataset(opt.dataset_dir, split='test', split_='test', img_size=opt.image_size, is_train=False)
#     train_length = train_dataset.__len__()
#     val_length = val_dataset.__len__()
#
#     logging.info('STARTING Dataloading')
#
#     train_loader = torch.utils.data.DataLoader(train_dataset,
#                                                batch_size=opt.batch_size,
#                                                shuffle=True,
#                                                num_workers=opt.num_workers,
#                                                pin_memory=True)
#     val_loader = torch.utils.data.DataLoader(val_dataset,
#                                              batch_size=opt.batch_size,
#                                              shuffle=True,
#                                              num_workers=opt.num_workers,
#                                              pin_memory=True)
#     return train_loader, val_loader, train_length, val_length
#
# def get_test_loaders(opt, batch_size=None):
#
#     if not batch_size:
#         batch_size = opt.batch_size
#
#     logging.info('STARTING Dataset Creation')
#
#     test_dataset = dataloader.CDDataset(opt.dataset_dir, split='test', split_='test', img_size=opt.image_size, is_train=False)
#
#     logging.info('STARTING Dataloading')
#
#     test_loader = torch.utils.data.DataLoader(test_dataset,
#                                              batch_size=batch_size,
#                                              shuffle=False,
#                                              num_workers=opt.num_workers)
#     return test_loader
#
# def get_TTA_test_loaders(opt, batch_size=None):
#     if not batch_size:
#         batch_size = opt.batch_size
#
#     logging.info('STARTING Dataset Creatiun.')
#
#     test_dataset = TTACDDataset(opt.dataset_dir, split='test', img_size=256)
#
#     logging.info('STARTING Dataloading')
#
#     test_loader = torch.utils.data.DataLoader(test_dataset,
#                                               batch_size=batch_size,
#                                               shuffle=False,
#                                               num_workers=opt.num_workers)
#     return test_loader
#
# def get_tta_test_loaders(opt, batch_size=None):
#     if not batch_size:
#         batch_size = opt.batch_size
#
#     logging.info('STARTING Dataset Creatiun.')
#
#     test_dataset = ttaCDDataset(opt.dataset_dir, split='test', img_size=256)
#
#     logging.info('STARTING Dataloading')
#
#     test_loader = torch.utils.data.DataLoader(test_dataset,
#                                               batch_size=batch_size,
#                                               shuffle=False,
#                                               num_workers=opt.num_workers)
#     return test_loader

def get_criterion(opt):
    """get the user selected loss function

    Parameters
    ----------
    opt : dict
        Dictionary of options/flags

    Returns
    -------
    method
        loss function

    """
    if opt.loss_function == 'celoss':
        criterion = cross_entropy
    elif opt.loss_function == 'DiceLoss':
        criterion = dice_loss
    elif opt.loss_function == 'Bce_DiceLoss':
        criterion = Bce_DiceLoss
    elif opt.loss_function == 'weightbce':
        criterion = WeightedBCE(weights=[0.2,0.8])
    elif opt.loss_function == 'bceanddiceloss':
        criterion = BceAndDiceLoss(alpha=0.5)
    elif opt.loss_function == 'DSIFN_loss':
        criterion = DSIFN_loss
    elif opt.loss_function == 'snunetloss':
        criterion = hybrid_loss
    elif opt.loss_function == 'ceanddiceloss':
        criterion = ceanddiceloss
    elif opt.loss_function == 'bceanddiceloss':
        criterion = bceanddiceloss(alpha=0.5)
    elif opt.loss_function == 'binary_cross_entropy':
        criterion = binary_cross_entropy
    elif opt.loss_function == 'bce_edge_loss':
        criterion = bce_edge_loss(batch=True, use_edge=True)
    elif opt.loss_function == 'bce_with_logit':
        criterion = bce_with_logit(opt.class_weight)
    elif opt.loss_function == 'balanced_bce_with_logit':
        criterion = Balanced_CE()
    elif opt.loss_function == 'GHM':
        criterion = GHM_Loss(bins=10, alpha=0.5)
    elif opt.loss_function == 'bce_lovasz_loss':
        criterion = bce_lovasz_loss
    elif opt.loss_function == 'bce_edgeGHM_loss':
        criterion = edge_GHM_Loss(bins=4, alpha=0.5, gamma=1, weight=opt.class_weight)
    elif opt.loss_function == 'STANet_BCL':
        criterion = STANet_BCL()
    elif opt.loss_function == 'FocalLoss':
        criterion = FocalLoss(gamma=0, alpha=None)
    return criterion

# from cnn_with_transformer.network import Network
# from cnn_with_transformer.network import Network
# from cnn_with_transformer.pyramid_network1 import Network
# from cnn_with_transformer.pyramid_network2 import Network
# from cnn_with_transformer.pyramid_network6 import Network\
# from model.MultiscaleTransformerCD import Network
# from model.STANet.STANet import STANet
# from model.FC_EF import Unet
# from model.FC_EF_Res import FresUNet
# from model.siamunet_conc import SiamUnet_conc
# from model.siamunet_diff import SiamUnet_diff
# from model.BIT_CD.networks import BASE_Transformer
# from model.UNet_MSOF import Model
# from model.SNUNet import SNUNet_ECAM
# from model.DSIFN import DSIFN
# from model.MultiscaleTransformerCD import Network
# from model.MSCMA_ACFF import net as Network
# def load_model(opt, device):
#     model = Network().to(device)
#     return model


# def load_model(opt, device):
#     """Load the model
#
#     Parameters
#     ----------
#     opt : dict
#         User specified flags/options
#     device : string
#         device on which to train model
#
#     """
#     # device_ids = list(range(opt.num_gpus))
#     # model = DSIFN().to(device)
#     model = Network().to(device)#MSCMA_ACFF
#     # model = BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4,
#     #                        with_pos='learned', enc_depth=1, dec_depth=8).to(device)
#     # model = Unet(in_channels=6, out_channels=2).to(device)
#     # model = FresUNet(in_channels=6, out_channels=2).to(device)
#     # model = SiamUnet_conc(in_channels=3, out_channels=2).to(device)
#     # model = SiamUnet_diff(in_channels=3, out_channels=2).to(device)
#     # model = Model().to(device)
#     # model = DSIFN().to(device)
#     # model = SNUNet_ECAM(in_ch=3, out_ch=2).to(device)
#     # model = Network(opt, _channels=[64, 128, 256, 512], dropout=0.).to(device)
#     # model = Model(img_size=256, in_channels=3, embed_dims=[64,128,320,512], num_heads=[1,2,4,8], mlp_ratio=[2,2,4,4],
#     #               drop_path=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm, act_layer=nn.GELU,
#     #               depths=[3,4,6,3],mlp_in_channels=[64,128,320,512], mlp_embed_dim=64).to(device)
#     # model = Network(opt, backbone='resnet34', heads=8, dim_heads=64, encoder_depth=2, decoder_depth=4, tokens_channels=[64,128,256,512], tokens_len=32, dropout=0.).to(device)
#     # model = Network(opt, _channels=[64, 128, 256, 512], dropout=0.1).to(device)
#     # model = Network().to(device)
#     # model = STANet(backbone='resnet18', output_stride=32, f_c=64, in_c=3, ds=1, mode='PAM').to(device)
#
#     # model = Model(backbone='resnet34').to(device)
#
#     return model

def pre_metric_trans(image):
    if len(image.shape) == 3:
        n, h, w = image.shape
    elif len(image.shape) == 4:
        n, c, h, w = image.shape
    image = torch.reshape(image, (n, 1, h, w))
    img1 = image.permute(1, 2, 0, 3) * 255

    img1 = torch.reshape(img1, (1, h, n * w))
    # img1 = img1.cpu().to(torch.uint8)
    # img1 = np.asarray(img1.cpu()) * 255
    img1 = TF.to_pil_image(img1.cpu().to(torch.uint8))
    return img1

def image_metric_trans(image):
    n, c, h, w = image.shape
    if c == 3:
        img = image.permute(1, 2, 0, 3) * 0.5 + 0.5
        img = torch.reshape(img, (c, h, n*w))
        img = TF.to_pil_image(img.cpu())
    elif c == 1:
        img = image.permute(1, 2, 0, 3) * 255
        img = torch.reshape(img, (c, h, n * w))
        # img = img.cpu()
        img = TF.to_pil_image(img.cpu())
    elif c == 4:
        # 提取RGB通道，忽略透明度通道
        img = image[3, :, :].permute(1, 2, 0).cpu()
        img = (img * 0.5 + 0.5) * 255
        img = img.numpy().clip(0, 255).astype(np.uint8)
        img = Image.fromarray(img)
    return img

def batch_splice(batch_img1, batch_img2, labels, predicts):
    img1 = image_metric_trans(batch_img1)
    img2 = image_metric_trans(batch_img2)
    labels = image_metric_trans(labels)
    predicts = pre_metric_trans(predicts)
    size = img1.size
    joint = Image.new('RGB', (size[0], size[1]*4))
    # joint = Image.new('RGB', (size[0], size[1] * 4))
    local1, local2, local3, local4 = (0, 0), (0, size[1]), (0, size[1]*2), (0, size[1]*3)
    # local1, local2, local3 = (0, 0), (0, size[1]), (0, size[1] * 2)

    joint.paste(img1, local1)
    joint.paste(img2, local2)
    joint.paste(labels, local3)
    joint.paste(predicts, local4)
    return joint

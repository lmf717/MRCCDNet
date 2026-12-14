import time
import torch
import json
import argparse as ag


import torch.optim as optim

from util.helpers import get_criterion
import os
import glob
import random
import numpy as np
from util.metric_tool import ConfuseMatrixMeter
from util.losses import bce_with_logit, GHM_Loss
from tqdm import tqdm

import logging
import torch
import torch.utils.data
import numpy as np
# import dataloader.GloucesterI_dataloader as dataloader
import dataloader.use.CAU_TTV_White_4_1_dataloader as dataloader

# from model.HFA_PANet.MASNet2 import FPANet_NoSaim as Network
from model.MRCCDNet import MRCCDNet as Network
# from model.SSL.AblationExperiment.CMACDNet_noFAM import net as Network
def get_loaders(opt):
    logging.info('STARTING Dataset Creation')

    train_dataset = dataloader.CDDataset(opt.dataset_dir, split='train', split_='train', img_size=opt.image_size, is_train=True)
    val_dataset = dataloader.CDDataset(opt.dataset_dir, split='test', split_='test', img_size=opt.image_size, is_train=False)
    train_length = train_dataset.__len__()
    val_length = val_dataset.__len__()

    logging.info('STARTING Dataloading')

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=opt.batch_size,
                                               shuffle=True,
                                               num_workers=opt.num_workers,
                                               pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=opt.batch_size,
                                             shuffle=True,
                                             num_workers=opt.num_workers,
                                             pin_memory=True)
    return train_loader, val_loader, train_length, val_length
# def get_parser_with_args(metadata_json='metadata_4_1_CAU_TTV_White.json'):
def get_parser_with_args(metadata_json='metadata_3_1_Ombria.json'):
# def get_parser_with_args(metadata_json='metadata_3_1_GF-HCD.json'):
    parser = ag.ArgumentParser(description='Training change detection network')

    with open(metadata_json, 'r') as fin:
        metadata = json.load(fin)
        parser.set_defaults(**metadata)
        return parser, metadata

    return None

if __name__ == '__main__':
    """
    Initialize Parser and define arguments
    """

    parser, metadata = get_parser_with_args()
    opt = parser.parse_args()


    """
    Set up environment: define paths, download data, and set device
    """
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(dev)
    def seed_torch(seed):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    seed_torch(seed=777)
    # seed_torch(seed=2024)
    # seed_torch(seed=3047)
    train_loader, val_loader, train_length, val_length = get_loaders(opt)

    """
    Load Model then define other aspects of the model
    """

    model = Network().to(dev)
    '''
    model = Network()
    model.initialize()
    model.to(dev)
    '''
    # model = load_model(opt, dev)
    # model = torch.load("D:/code/contrastmodel/tmp1/MultiscaleTransformerCD_test5/best_epoch=80.pt")

    criterion = get_criterion(opt)
    # Be careful when you adjust learning rate, you can refer to the linear scaling rule
    # optimizer = torch.optim.SGD(model.parameters(), lr=opt.learning_rate, momentum=0.9, weight_decay=5e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.learning_rate, weight_decay=0.0001)
    # optimizer = torch.optim.AdamW([{'params': re_params, 'weight_decay': 0.01},
    #                                {'params': nonre_params, 'weight_decay': 0}],
    #                               lr=opt.learning_rate)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)


    def lambda_rule(epoch):
        lr_l = 1.0 - epoch / float(opt.epochs + 1)
        # lr_l = 1.1 ** (epoch + 10)
        # lr_l = 0.98 ** epoch
        return lr_l

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)

    if not os.path.exists('./results'):
        os.mkdir('./results')
    if not os.path.exists('./results/{}_{}_{}_{}'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset)):
        os.mkdir('./results/{}_{}_{}_{}'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset))
    if not os.path.exists('./results/{}_{}_{}_{}/val_vis'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset)):
        os.mkdir('./results/{}_{}_{}_{}/val_vis'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset))
    if not os.path.exists('./results/{}_{}_{}_{}/checkpoint'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset)):
        os.mkdir('./results/{}_{}_{}_{}/checkpoint'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset))
    if not os.path.exists('./results/{}_{}_{}_{}/best'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset)):
        os.mkdir('./results/{}_{}_{}_{}/best'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset))
    if not os.path.exists('./results/{}_{}_{}_{}/txt'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset)):
        os.mkdir('./results/{}_{}_{}_{}/txt'.format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset))

    running_metric = ConfuseMatrixMeter(n_class=2)
    max_F1_val = 0
    cur_iter = 0
    resume = True  # 设置是否需要从上次的状态继续训练
    if resume:
        checkpoint_path = os.path.join("./results/{}_{}_{}_{}/checkpoint".format(opt.project_name,opt.batch_size,opt.loss_function,opt.dataset))
        checkpoint_files = glob.glob(os.path.join(checkpoint_path, "*.pt"))
        checkpoint_files.sort(key=os.path.getmtime)  # 按修改时间排序，最新的在最后

        if checkpoint_files:
            checkpoint_file = checkpoint_files[-1]  # 获取最新的检查点文件
            print("Resume from checkpoint: {}".format(checkpoint_file))
            checkpoint = torch.load(checkpoint_file)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch  = checkpoint['epoch']+1
            cur_iter = start_epoch * train_length ###################
            print("====>loaded checkpoint (epoch{})".format(checkpoint['epoch']))
        else:
            print("====>no checkpoint found.")
            start_epoch = 1  # 如果没进行训练过，初始训练epoch值为0
        print('start_epoch:', start_epoch)
    for epoch in range(start_epoch,opt.epochs+1):
        batch_id = 0

        """
        Begin Training
        """
        model.train()
        train_batch_iter = 0
        val_batch_iter = 0
        train_total_batch = int(train_length / opt.batch_size)
        val_total_batch = int(val_length / opt.batch_size)

        t_loss = 0
        t_loss1 = 0
        for batch_id, batch in enumerate(train_loader, 0):
            print("epoch {} info_train ".format(epoch) + str(train_batch_iter) + " - " + str(train_batch_iter+opt.batch_size))
            train_batch_iter = train_batch_iter+opt.batch_size
            batch_img1 = batch['A'].to(dev)
            batch_img2 = batch['B'].to(dev)
            labels = batch['L'].to(dev)
            start_time = time.time()
            cur_iter = epoch * train_length

            # Zero the gradient
            optimizer.zero_grad()
            print(f"Training - batch_img1 shape: {batch_img1.shape} | 通道数: {batch_img1.shape[1]}")  # 通道数为shape[1]
            print(f"Training - batch_img2 shape: {batch_img2.shape} | 通道数: {batch_img2.shape[1]}")
            print(f"Training - labels shape: {labels.shape} | 通道数/类别数: {labels.shape[1] if len(labels.shape) > 1 else 1}")

            # Get model predictions, calculate loss, backprop
            # cd_preds, _, _, _ = model(batch_img1, batch_img2)
            cd_preds = model(batch_img1, batch_img2)
            print(type(cd_preds))
            # print('label:',labels.shape)
            # print('cd_preds:',cd_preds.shape)
            if opt.deep_supervise == False:
                # cd_loss = criterion(cd_preds[-1], labels)
                cd_loss = criterion(cd_preds, labels)
            elif opt.deep_supervise == True:
                loss1 = criterion(cd_preds[0], labels)
                loss2 = criterion(cd_preds[1], labels)
                loss3 = criterion(cd_preds[2], labels)
                loss4 = criterion(cd_preds[3], labels)
                loss5 = criterion(cd_preds[4], labels)
                cd_loss = loss1 + loss2 + loss3 + loss4 + loss5
            loss = cd_loss
            # t_loss += loss.item()
            t_loss += loss.item()

            loss.backward()
            optimizer.step()

            time_taken = time.time() - start_time


            # cd_preds = torch.sigmoid(cd_preds[-1])
            # cd_preds = cd_preds[-1]
            # cd_preds = cd_preds[-1]###################################################################################################
            _, cd_preds = torch.max(cd_preds, 1)
            # cd_preds = torch.where(cd_preds>=0.5, torch.ones_like(cd_preds), torch.zeros_like(cd_preds))

            if batch_id % 200 == 0:
                train_pre_img1 = batch_img1.detach()
                train_pre_img2 = batch_img2.detach()
                train_pre_labels = labels.detach()
                train_pre_predict = cd_preds.detach()
                # print(train_pre_img1.shape, train_pre_img2.shape, train_pre_labels.shape, train_pre_predict.shape)
                # predict = batch_splice(train_pre_img1, train_pre_img2, train_pre_labels, train_pre_predict)
                # predict.save('./results/{}_{}_{}_{}/val_vis/train_{}_{}.png'.format(opt.project_name, opt.batch_size, opt.loss_function,
                #                                         opt.dataset, epoch, batch_id + 1))
            current_score = running_metric.update_cm(pr=cd_preds.detach().cpu().numpy(), gt=labels.detach().cpu().numpy())

            del batch_img1, batch_img2, labels

            train_all_iter = train_length * opt.epochs
            train_all_iter_correct = (train_total_batch + 1) * opt.batch_size * opt.epochs
            if train_batch_iter % train_length == 0 or train_batch_iter % ((train_total_batch + 1) * opt.batch_size) == 0:
                one_time = time_taken / opt.batch_size / 3600
                epoch_time = one_time * train_length
                train_res_time = (train_all_iter - cur_iter) * one_time
                print('\riteration: [%d/%d]  epoch_time:%.3fh time:%.3fh' % (
                    cur_iter, train_all_iter, epoch_time, train_res_time)) #########################
            # if train_batch_iter % ((train_total_batch + 1) * opt.batch_size) == 0:
            #     train_res_time = (train_all_iter_correct - cur_iter) * time_taken / 3600
            #     print('\riteration: [%d/%d]  time:%.3fh' % (
            #         cur_iter, train_all_iter_correct, train_res_time))

        scores_dict_tr = running_metric.get_scores()
        running_metric.clear()
        train_loss = t_loss / train_total_batch
        scheduler.step()
        ########################################################################################################################################

        """
        Begin Validation
        """
        if epoch == 1:
            best_precision = 0
            best_recall = 0
            best_F1_scores = 0
            best_OA = 0
            best_F1 = 0
            best_IOU = 0

        model.eval()
        v_loss = 0
        with torch.no_grad():
            for batch_id, batch in enumerate(val_loader, 0):
                print("epoch {} info_val ".format(epoch) + str(val_batch_iter) + " - " + str(val_batch_iter + opt.batch_size))
                val_batch_iter = val_batch_iter + opt.batch_size
                batch_img1 = batch['A'].to(dev)
                batch_img2 = batch['B'].to(dev)
                labels = batch['L'].to(dev)
                start_time = time.time() #########
                cur_iter = epoch * val_length #########
                # Get predictions and calculate loss
                # cd_preds, _, _, _ = model(batch_img1, batch_img2)
                cd_preds = model(batch_img1, batch_img2)
                # cd_loss = criterion(cd_preds[-1], labels)
                cd_loss = criterion(cd_preds, labels)
                v_loss += cd_loss.item()
                time_taken = time.time() - start_time ########
                val_res_time = (val_length * opt.epochs - cur_iter) * time_taken / 3600
                # cd_preds = torch.sigmoid(cd_preds[-1])
                # cd_preds = cd_preds[-1]

                _, cd_preds = torch.max(cd_preds, 1)
                # cd_preds = torch.where(cd_preds>=0.5, torch.ones_like(cd_preds), torch.zeros_like(cd_preds))

                if (batch_id + 1) % 100 == 0:
                    val_pre_img1 = batch_img1.detach()
                    val_pre_img2 = batch_img2.detach()
                    val_pre_labels = labels.detach()
                    val_pre_predict = cd_preds.detach()
                    # predict = batch_splice(val_pre_img1, val_pre_img2, val_pre_labels, val_pre_predict)
                    # predict.save('./results/{}_{}_{}_{}/val_vis/val_{}_{}.png'.format(opt.project_name, opt.batch_size,
                    #                                                                 opt.loss_function,
                    #                                                                 opt.dataset, epoch, batch_id + 1))
                current_score = running_metric.update_cm(pr=cd_preds.detach().cpu().numpy(), gt=labels.detach().cpu().numpy())

                del batch_img1, batch_img2, labels

                val_all_iter = val_length * opt.epochs
                val_all_iter_correct = (val_total_batch + 1) * opt.batch_size * opt.epochs
                if val_batch_iter % val_length == 0 or val_batch_iter % ((val_total_batch + 1) * opt.batch_size) == 0:
                    one_time = time_taken / opt.batch_size / 3600
                    epoch_time = one_time * val_length
                    val_res_time = (val_all_iter - cur_iter) * one_time
                    # val_res_time = (opt.epochs - epoch) * val_length * time_taken / opt.batch_size / 3600
                    print('\riteration: [%d/%d] epoch_time:%.3fh time: %.3fh res_alltime: %.3fh' % (
                        cur_iter, val_length * opt.epochs, epoch_time, val_res_time, train_res_time + val_res_time))
                # if val_batch_iter % ((val_total_batch + 1) * opt.batch_size) == 0:
                #     val_res_time = (val_all_iter_correct - cur_iter) * time_taken / 3600
                #     print('\riteration: [%d/%d] time: %.3fh res_alltime: %.3fh' % (
                #         cur_iter, val_all_iter_correct, val_res_time, train_res_time + val_res_time))

            scores_dict_val = running_metric.get_scores()
            running_metric.clear()
            val_loss = v_loss/val_total_batch
            with open('./results/{}_{}_{}_{}/txt/log.txt'.format(opt.project_name, opt.batch_size, opt.loss_function, opt.dataset), 'a') as f:
                if epoch == 1:
                    f.write("image_size:{}, \nnum_workers:{}, \nepochs:{}, \nbatch_size:{}, \nlearning_rate:{}, "
                            "\nloss_function:{}, \nloss_class_weight:{}, \ndataset:{}, \nmodel:{}, \ndeep_supervise:{}, "
                            "\n\nbackbone:{}, \ndeep_stem:{}, \nsa_module:{}, \nsuper_tokens:{}, \ntransformer_heads:{}, "
                            "\ndim_heads:{}, \nencoder_depth:{}, \ndecoder_depth:{},"
                            "\ntokens_len:{}, \npool_size:{}".
                            format(opt.image_size, opt.num_workers, opt.epochs, opt.batch_size, opt.learning_rate,
                                   opt.loss_function,
                                   opt.class_weight, opt.dataset_dir, opt.model, opt.deep_supervise, opt.backbone,
                                   opt.deep_stem,
                                   opt.sa_module, opt.super_tokens, opt.heads, opt.dim_heads, opt.encoder_depth,
                                   opt.decoder_depth,
                                   opt.tokens_len, opt.pool_sizes) + '\n')
                    f.write("\n%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s" % ('Epoch',
                                'OA_tr', 'mpre_tr', 'mrec_tr','miou_tr', 'mF1_tr', 'Loss_tr',
                                'precision_1_tr','recall_1_tr','F1_1_tr','IoU_1_tr',
                                 'OA_val', 'mpre_val', 'mrec_val','miou_val', 'mF1_val','Loss_val',
                                'precision_1_val', 'recall_1_val', 'F1_1_val', 'IoU_1_val','miou_val'))

                # 'lr':scheduler.get_last_lr()
                f.write("\n%d\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f\t\t%.8f" % (epoch,
                                 scores_dict_tr['acc'],scores_dict_tr['mprecision'],scores_dict_tr['mrecall'],scores_dict_tr['mF1'],scores_dict_tr['miou'],
                                 scores_dict_tr['precision_1'],scores_dict_tr['recall_1'],scores_dict_tr['F1_1'],scores_dict_tr['iou_1'],
                                 train_loss,
                                 scores_dict_val['acc'],scores_dict_val['mprecision'],scores_dict_val['mrecall'],scores_dict_val['mF1'],scores_dict_val['miou'],
                                 scores_dict_val['precision_1'],scores_dict_val['recall_1'],scores_dict_val['F1_1'],scores_dict_val['iou_1'],val_loss,scores_dict_val['miou']))
                # torch.save(model,'./results/{}_{}_{}_{}/checkpoint/best_epoch={}.pt'.format(opt.project_name, opt.batch_size, opt.loss_function, opt.dataset, epoch))
                torch.save({'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'exp_lr_scheduler_state_dict': scheduler.state_dict(),
                            }, './results/{}_{}_{}_{}/checkpoint/epoch={}.pt'.format(opt.project_name, opt.batch_size,
                                                                                       opt.loss_function, opt.dataset, epoch))
                if epoch > 50 and max_F1_val <= scores_dict_val['F1_1']:
                    max_F1_val = scores_dict_val['F1_1']
                    torch.save(model.state_dict(),'./results/{}_{}_{}_{}/best/best_epoch={}.pt'.format(opt.project_name, opt.batch_size,
                                                                                       opt.loss_function, opt.dataset,epoch))
                if epoch == opt.epochs:
                    torch.save(model, './results/{}_{}_{}_{}/checkpoint/last_epoch.pt'.format(opt.project_name,
                                                                                                  opt.batch_size,
                                                                                                  opt.loss_function,
                                                                                                  opt.dataset))
            print('Done!')
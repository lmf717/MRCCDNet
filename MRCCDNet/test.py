'''
This file is used to save the output image
'''
import logging
import time

import torch.utils.data
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support as prfs
from sklearn.metrics import confusion_matrix
# from util.parser import get_parser_with_args

import os
from tqdm import tqdm
import cv2
import numpy
# from train import opt
import sys
import json
import argparse as ag
from util.metric_tool import ConfuseMatrixMeter
# from model.CMFNet import CMFNet as Network
# # import dataloader.GloucesterI_dataloader as dataloader
import dataloader.use.CAU_TTV_White_4_1_dataloader as dataloader
# from model.SSL.AblationExperiment.CMACDNet_noFAM_noAUM_noCMGF_noCMAF import net as Network
# from model.SSL.AblationExperiment.CMACDNet_noAUM_noCMGF_noCMAF import net as Network
# from model.SSL.AblationExperiment.CMACDNet_noCMAF_noCMGF import net as Network
from model.MRCCDNet import MMCD as Network
# import dataloader.FTransUNet.Ombria_dataloader as dataloader
dev = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
def get_test_loaders(opt, batch_size=None):
    if not batch_size:
        batch_size = opt.batch_size

    logging.info('STARTING Dataset Creation')

    test_dataset = dataloader.CDDataset(opt.dataset_dir, split='test', split_='test', img_size=opt.image_size, is_train=False)

    logging.info('STARTING Dataloading')

    test_loader = torch.utils.data.DataLoader(test_dataset,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             num_workers=opt.num_workers)
    return test_loader


# def get_parser_with_args(metadata_json='metadata_4_1_CAU_TTV_White.json'):
def get_parser_with_args(metadata_json='metadata_3_1_Ombria.json'):
# def get_parser_with_args(metadata_json='metadata_3_1_GF-HCD.json'):
    parser = ag.ArgumentParser(description='Training change detection network')

    with open(metadata_json, 'r') as fin:
        metadata = json.load(fin)
        parser.set_defaults(**metadata)
        return parser, metadata

    return None

def main():
    parser, metadata = get_parser_with_args()
    opt = parser.parse_args()
    epoch = 'best_epoch=83.pt'
    if not os.path.exists(
            './results/{}_{}_{}_{}/output'.format(opt.project_name, opt.batch_size, opt.loss_function, opt.dataset)):
        os.mkdir(
            './results/{}_{}_{}_{}/output'.format(opt.project_name, opt.batch_size, opt.loss_function, opt.dataset))
    test_loader = get_test_loaders(opt, batch_size=1)
    path = './results/{}_{}_{}_{}/best/{}'.format(opt.project_name, opt.batch_size, opt.loss_function, opt.dataset,
                                                  epoch)  # the path of the model

    model = Network().to(dev)
    # model = torch.load(path)
    model.load_state_dict(torch.load(path), strict=False)

    # checkpoint = torch.load(path, map_location=dev)
    # model.load_state_dict(checkpoint['model_state_dict'])

    c_metric = {'tn': 0, 'fp': 0, 'fn': 0, 'tp': 0}
    model.eval()
    running_metric = ConfuseMatrixMeter(n_class=2)
    batch_id = 0
    start = time.time()
    with torch.no_grad():
        for batch in test_loader:
            batch_id = batch_id + 1
            # print(batch_id)
            # batch_img1 = batch_img1.float().to(dev)
            # batch_img2 = batch_img2.float().to(dev)
            # labels = labels.long().to(dev)
            batch_img1 = batch['A'].to(dev)
            batch_img2 = batch['B'].to(dev)
            # batch_img2_1 = batch_img2[:, 0, :, :]
            # labels = batch['L'][-1].to(dev)###################################################
            labels = batch['L'].to(dev)  ######################################################
            name_with_extension = str(batch['name'][0])
            # name = str(batch['name'][0])
            # print(name)

            cd_preds = model(batch_img1, batch_img2)
            # cd_preds = cd_preds[-1]  #############################33
            _, cd_preds = torch.max(cd_preds, 1)
            # cd_preds = torch.where(cd_preds >= 0.5, torch.ones_like(cd_preds), torch.zeros_like(cd_preds))

            # save predict output
            cd_preds_out = cd_preds.data.cpu().numpy()
            cd_preds_out = cd_preds_out.squeeze() * 255
            print(cd_preds_out.shape)
            print(labels.shape)
            file_path = './results/{}_{}_{}_{}/output/{}'.format(opt.project_name, opt.batch_size, opt.loss_function,
                                                              opt.dataset,name_with_extension)  # 完整的结果图片路径
            cv2.imwrite(file_path, cd_preds_out)  # 保存预测输出图片
            # cv2.imwrite('D:/code/Comparemodel/tmp/消融实验/{}/output/{}'.format(opt.project_name, batch_id) +'.png', cd_preds_out)

            current_score = running_metric.update_cm(pr=cd_preds.detach().cpu().numpy(),
                                                     gt=labels.detach().cpu().numpy())
    end = time.time()
    scores_dict = running_metric.get_scores()
    with open('./results/{}_{}_{}_{}/txt//test_log.txt'.format(opt.project_name, opt.batch_size, opt.loss_function,
                                                               opt.dataset), 'a') as f:
        f.write('project_name:{}'.format(opt.project_name) + '\n')
        f.write('model:{}'.format(opt.model))
        f.write('dataset:{}'.format(opt.dataset_dir) + '\n')
        f.write('epoch:{}'.format(opt.epochs) + '\n')
        f.write('learning_rate:{}'.format(opt.learning_rate) + '\n')
        f.write('loss_function:{}'.format(opt.loss_function) + '\n')
        f.write('class_weight:{}'.format(opt.class_weight) + '\n')
        f.write('batch_size:{}'.format(opt.batch_size) + '\n')
        f.write('OA:{}'.format(scores_dict['acc']) + '\n')
        f.write('mprecision:{}'.format(scores_dict['mprecision']) + '\n')
        f.write('mrecall:{}'.format(scores_dict['mrecall']) + '\n')
        f.write('mF1_scores:{}'.format(scores_dict['mF1']) + '\n')
        f.write('precision:{}'.format(scores_dict['precision_1']) + '\n')
        f.write('recall:{}'.format(scores_dict['recall_1']) + '\n')
        f.write('F1_scores:{}'.format(scores_dict['F1_1']) + '\n')
        f.write('IoU:{}'.format(scores_dict['iou_1']) + '\n')
        f.write('mIoU:{}'.format(scores_dict['miou']) + '\n')
        f.write('\n')

if __name__ == '__main__':
    main()
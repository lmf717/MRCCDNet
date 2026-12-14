import os
from PIL import Image
import numpy as np
from torch.utils import data
from dataloader.use.CAU_TTV_White_4_1_transformer import DataAugmentation

class CDDataset(data.Dataset):
    def __init__(self, root_dir, split='train', split_='train', img_size=256, is_train=True):
        super(CDDataset, self).__init__()
        self.root_dir = root_dir
        self.img_size = img_size
        self.split = split
        self.list_path = os.path.join(self.root_dir, self.split + '.txt')
        with open(self.list_path, 'r') as file:
            self.img_name = file.readlines()
        self.img_name = np.loadtxt(self.list_path, dtype=np.str_)
        if is_train:
            self.augm = DataAugmentation(
                img_size=self.img_size,
                with_random_hflip=False,
                with_random_vflip=False,
                with_random_rotate=False,
                with_scale_random_crop=False,
                with_random_blur=False,
                random_color_tf=False,
                to_tensor=True
            )
        else:
            self.augm = DataAugmentation(
                img_size=self.img_size,
                to_tensor=True
            )


    def __getitem__(self, index):
        name = self.img_name[index]
        A_path = os.path.join(self.root_dir, self.split, 'A', self.img_name[index])
        B_path = os.path.join(self.root_dir, self.split, 'B', self.img_name[index])
        label_path = os.path.join(self.root_dir, self.split, 'label', self.img_name[index])

        img_A = np.asarray(Image.open(A_path))
        img_B = np.asarray(Image.open(B_path))




        '''Ombria dataset'''
        img_A_stacked = np.concatenate([img_A] * 4, axis=2)
        # # 添加透明通道
        alpha_channel = np.full_like(img_A[:, :, :1], 255)  # 创建与图像大小相同的透明通道
        img_A = np.concatenate([img_A_stacked, alpha_channel], axis=2)
        img_B = np.concatenate([img_B[:, :, np.newaxis]] * 2, axis=2)



        '''GloucesterI dataset'''
        # img_B = img_B[:, :, 0]

        '''CAU_flood'''
        # # 将图像复制为四个通道叠加
        # img_A_stacked = np.concatenate([img_A] * 3, axis=2)
        # # 添加透明通道
        # alpha_channel = np.full_like(img_A[:, :, :1], 255)  # 创建与图像大小相同的透明通道
        # img_A = np.concatenate([img_A_stacked, alpha_channel], axis=2)
        # img_B = np.concatenate([img_B[:, :, np.newaxis]] * 2, axis=2)

        # '''CAU_flood'''
        # if img_A.shape[2] == 4:  # RGBA图像
        #     img_A = img_A[:, :, :3]  # 取前3个通道（RGB）
        #
        # # SAR图像：1通道 → 3通道（通过通道复制）
        # if len(img_B.shape) == 2:  # 单通道图像
        #     img_B = np.stack([img_B] * 3, axis=2)  # 复制为3通道
        # elif img_B.shape[2] == 1:  # 单通道但有多余维度
        #     img_B = np.concatenate([img_B] * 3, axis=2)  # 复制为3通道

        label = np.array(Image.open(label_path).convert("L"), dtype=np.uint8)
        label = (label > 0) * 255
        label = label // 255
        [img_A], [img_B], [label] = self.augm.transform([img_A], [img_B], [label])
        return {'name': str(name), 'A': img_A, 'B': img_B, 'L': label}

    def __len__(self):
        return len(self.img_name)



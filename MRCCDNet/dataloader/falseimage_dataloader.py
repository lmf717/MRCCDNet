import os
from PIL import Image
import numpy as np
from torch.utils import data
from dataloader.falseimage_transformer import DataAugmentation

class CDDataset(data.Dataset):
    def __init__(self, root_dir, split='train', split_='train', img_size=256, is_train=True):
        super(CDDataset, self).__init__()
        self.root_dir = root_dir
        self.img_size = img_size
        self.split = split
        self.list_path = os.path.join(self.root_dir, self.split + '.txt')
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
        A_path = os.path.join(self.root_dir, self.split, 'NDWI', self.img_name[index])
        B_path = os.path.join(self.root_dir, self.split, 'B', self.img_name[index])
        label_path = os.path.join(self.root_dir, self.split, 'label', self.img_name[index])

        img_A = np.asarray(Image.open(A_path))
        img_A = np.concatenate([img_A[:, :, np.newaxis]] * 13, axis=2)
        img_B = np.asarray(Image.open(B_path))
        img_B = np.concatenate([img_B[:, :, np.newaxis]] * 2, axis=2)
        # label = np.array(Image.open(label_path), dtype=np.uint8)[:,:,0]
        label = np.array(Image.open(label_path).convert("L"), dtype=np.uint8)

        label = (label > 0) * 255
        label = label // 255
        [img_A], [img_B], [label] = self.augm.transform([img_A], [img_B], [label])
        return {'name': str(name), 'A': img_A, 'B': img_B, 'L': label}

    def __len__(self):
        return len(self.img_name)



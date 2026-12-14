import random
import numpy as np
from PIL import Image
from PIL import ImageFilter
import torchvision.transforms.functional as TF
from torchvision import transforms
import torch


class DataAugmentation:

    def __init__(self,
                 img_size,
                 with_random_hflip=False,
                 with_random_vflip=False,
                 with_random_rotate=False,
                 with_random_crop=False,
                 with_scale_random_crop=False,
                 with_random_blur=False,
                 random_color_tf=False,
                 to_tensor=True):
        self.img_size = img_size
        self.with_random_hflip = with_random_hflip
        self.with_random_vflip = with_random_vflip
        self.with_random_rotate = with_random_rotate
        self.with_random_crop = with_random_crop
        self.with_scale_random_crop = with_scale_random_crop
        self.with_random_blur = with_random_blur
        self.random_color_tf=random_color_tf
        self.to_tensor = to_tensor



    def transform(self, img_As, img_Bs, labels, to_tensor=True):
        # img_As = [convert_to_pil_image(img_A[:, :, :4]) for img_A in img_As]
        # img_As = [TF.to_pil_image(img_A) for img_A in img_As]
        # img_Bs = [TF.to_pil_image(img_B) for img_B in img_Bs]
        # # imgs = [TF.to_pil_image(img) for img in imgs]
        # labels = [TF.to_pil_image(label) for label in labels]

        if self.with_random_hflip and random.random() > 0.5:
            img_As = [TF.hflip(img_A) for img_A in img_As]
            img_Bs = [TF.hflip(img_B) for img_B in img_Bs]
            # imgs = [TF.hflip(img) for img in imgs]
            labels = [TF.hflip(label) for label in labels]

        if self.with_random_vflip and random.random() > 0.5:
            img_As = [TF.vflip(img_A) for img_A in img_As]
            img_Bs = [TF.vflip(img_B) for img_B in img_Bs]
            # imgs = [TF.vflip(img) for img in imgs]
            labels = [TF.vflip(label) for label in labels]

        if self.with_random_rotate and random.random() > 0.5:
            angles = [90, 180, 270]
            index = random.randint(0, 2)
            angle = angles[index]
            img_As = [TF.rotate(img_A) for img_A in img_As]
            img_Bs = [TF.rotate(img_B) for img_B in img_Bs]
            # imgs = [TF.rotate(img, angle) for img in imgs]
            labels = [TF.rotate(label, angle) for label in labels]

        if self.with_random_crop:
            i, j, h, w = transforms.RandomResizedCrop(size=self.img_size).get_params(img_A=img_As[0], scale=(0.8, 1.0),
                                                                                     ratio=(1, 1))
            img_As = [TF.resized_crop(img_A, i, j, h, w, size=(self.img_size, self.img_size), interpolation=Image.CUBIC)
                     for img_A in img_As]
            img_Bs = [TF.resized_crop(img_B, i, j, h, w, size=(self.img_size, self.img_size), interpolation=Image.CUBIC)
                     for img_B in img_Bs]
            labels = [
                TF.resized_crop(label, i, j, h, w, size=(self.img_size, self.img_size), interpolation=Image.NEAREST) for
                label in labels]

        if self.with_scale_random_crop:
            scale_range = [1, 1.2]
            target_scale = scale_range[0] + random.random() * (scale_range[1] - scale_range[0])
            img_As = [pil_rescale(img, target_scale, order=3) for img in img_As]
            img_Bs = [pil_rescale(img, target_scale, order=3) for img in img_Bs]
            labels = [pil_rescale(img, target_scale, order=0) for img in labels]

            imgsize = img_As[0].size  # h, w
            box = get_random_crop_box(imgsize=imgsize, cropsize=self.img_size)
            img_As = [pil_crop(img_A, box, cropsize=self.img_size, default_value=0) for img_A in img_As]
            img_Bs = [pil_crop(img_B, box, cropsize=self.img_size, default_value=0) for img_B in img_Bs]
            labels = [pil_crop(label, box, cropsize=self.img_size, default_value=255) for label in labels]

        if self.with_random_blur and random.random() > 0:
            radius = random.random()
            img_As = [img_A.filter(ImageFilter.GaussianBlur(radius=radius)) for img_A in img_As]
            img_Bs = [img_B.filter(ImageFilter.GaussianBlur(radius=radius)) for img_B in img_Bs]

        if self.random_color_tf:
            color_jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3)
            img_As = [color_jitter(img_A) for img_A in img_As]
            img_Bs = [color_jitter(img_B) for img_B in img_Bs]

        if to_tensor or self.to_tensor:
            img_As = [TF.to_tensor(img_A) for img_A in img_As]
            img_Bs = [TF.to_tensor(img_B) for img_B in img_Bs]
            labels = [TF.to_tensor(label) for label in labels]

        # 计算均值和标准差
        # mean_A, std_A =[0.1927, 0.2999, 0.2595, 0.4477], [0.1314, 0.1235, 0.1193, 0.1672]
        # mean_B, std_B =[0.5764], [0.1559]

        # mean_A, std_A =[49.13678836, 76.46577621, 66.16116637, 114.15234207], [45.74455006, 46.42331329, 45.12203118, 65.89364343]
        # mean_B, std_B =[146.98907708230664], [72.92074388120957]


        # mean_A, std_A =[0.5, 0.5, 0.5,0.5], [0.5, 0.5, 0.5,0.5]
        # mean_B, std_B =[0.5], [0.5]
        # mean_A, std_A =[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        # mean_B, std_B =[0.5], [0.5]
        # mean_A, std_A =[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        # mean_B, std_B =[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        mean_A, std_A =[0.5, 0.5, 0.5,0.5,0.5, 0.5, 0.5,0.5,0.5, 0.5, 0.5,0.5,0.5], [0.5, 0.5, 0.5,0.5,0.5, 0.5, 0.5,0.5,0.5, 0.5, 0.5,0.5,0.5]
        mean_B, std_B =[0.5,0.5], [0.5,0.5]
        img_As = [TF.normalize(img_A, mean=mean_A, std=std_A) for img_A in img_As]
        img_Bs = [TF.normalize(img_B, mean=mean_B, std=std_B) for img_B in img_Bs]
        return img_As, img_Bs, labels

def compute_mean_std(img_tensors):
            # 将图像张量堆叠为一个张量
    stacked_imgs = torch.stack(img_tensors, dim=0)

            # 计算均值和标准差
    mean = torch.mean(stacked_imgs, dim=(0, 2, 3))
    std = torch.std(stacked_imgs, dim=(0, 2, 3))

    return mean, std

def pil_crop(image, box, cropsize, default_value):
    assert isinstance(image, Image.Image)
    img = np.array(image)

    if len(img.shape) == 3:
        cont = np.ones((cropsize, cropsize, img.shape[2]), img.dtype)*default_value
    else:
        cont = np.ones((cropsize, cropsize), img.dtype)*default_value
    cont[box[0]:box[1], box[2]:box[3]] = img[box[4]:box[5], box[6]:box[7]]

    return Image.fromarray(cont)


def get_random_crop_box(imgsize, cropsize):
    h, w = imgsize
    ch = min(cropsize, h)
    cw = min(cropsize, w)

    w_space = w - cropsize
    h_space = h - cropsize

    if w_space > 0:
        cont_left = 0
        img_left = random.randrange(w_space + 1)
    else:
        cont_left = random.randrange(-w_space + 1)
        img_left = 0

    if h_space > 0:
        cont_top = 0
        img_top = random.randrange(h_space + 1)
    else:
        cont_top = random.randrange(-h_space + 1)
        img_top = 0

    return cont_top, cont_top+ch, cont_left, cont_left+cw, img_top, img_top+ch, img_left, img_left+cw


def pil_rescale(img, scale, order):
    assert isinstance(img, Image.Image)
    height, width = img.size
    target_size = (int(np.round(height*scale)), int(np.round(width*scale)))
    return pil_resize(img, target_size, order)


def pil_resize(img, size, order):
    assert isinstance(img, Image.Image)
    if size[0] == img.size[0] and size[1] == img.size[1]:
        return img
    if order == 3:
        resample = Image.BICUBIC
    elif order == 0:
        resample = Image.NEAREST
    return img.resize(size[::-1], resample)

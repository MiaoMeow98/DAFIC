# Copyright (c) Markus Hiller and Rongkai Ma -- 2022
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0.
# See licenses/Apache-2.0.txt and NOTICE.
# Modified by the DAFIC authors (2026) for RGB-D geometric adaptation.
# Those modifications are under the MIT License in the repository root.
# The original FewTURE / iBOT / DINO / timm code remains Apache-2.0.
#
"""
Dataloader build upon the DeepEMD repository, available under https://github.com/icoz69/DeepEMD/tree/master/Models/dataloader
"""
#
#
import os
import os.path as osp

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# class DatasetLoader(Dataset):

#     def __init__(self, setname, args, train_augmentation=None):

#         DATASET_DIR = os.path.join(args.data_path, 'cifar_fs')

#         # Set the path according to train, val and test
#         if setname == 'train':
#             THE_PATH = osp.join(DATASET_DIR, 'meta-train')
#             label_list = os.listdir(THE_PATH)
#         elif setname == 'test':
#             THE_PATH = osp.join(DATASET_DIR, 'meta-test')
#             label_list = os.listdir(THE_PATH)
#         elif setname == 'val':
#             THE_PATH = osp.join(DATASET_DIR, 'meta-val')
#             label_list = os.listdir(THE_PATH)
#         else:
#             raise ValueError('Incorrect set name. Please check!')

#         data = []
#         label = []


#         folders = [osp.join(THE_PATH, label) for label in label_list if os.path.isdir(osp.join(THE_PATH, label))]

#         # Get the images' paths and labels
#         for idx, this_folder in enumerate(folders):
#             this_folder_images = os.listdir(this_folder)
#             for image_path in this_folder_images:
#                 data.append(osp.join(this_folder, image_path))
#                 label.append(idx)

#         self.data = data
#         self.label = label
#         self.num_class = len(set(label))

#         # Transformation
#         if setname == 'train' and train_augmentation is not None:
#             self.transform = train_augmentation

#         elif (setname == 'val' or setname == 'test') and train_augmentation is None:
#             image_size = args.image_size
#             if image_size == 224:
#                 img_resize = 256
#             elif image_size == 84:
#                 img_resize = 92
#             else:
#                 ValueError('Image size not supported at the moment.')
#             self.transform = transforms.Compose([
#                 transforms.Resize([img_resize, img_resize]),
#                 transforms.CenterCrop(image_size),
#                 transforms.ToTensor(),
#                 transforms.Normalize((0.5071, 0.4866, 0.4409), (0.2009, 0.1984, 0.2023)) # Differs from ImageNet standard!
#             ])
#         else:
#             ValueError("Set name or train augmentation corrupt. Please check!")

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, i):
#         path, label = self.data[i], self.label[i]
#         image = self.transform(Image.open(path).convert('RGB'))
#         return image, label


# if __name__ == '__main__':
#     pass


import random
from torchvision import transforms
import torchvision.transforms.functional as TF
import torch
import numpy as np
import os
import os.path as osp
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms



def normalize_depth(depth_map: torch.Tensor):

    assert depth_map.ndim == 3 and depth_map.shape[0] == 1, "Expected depth map of shape [1, H, W]"
    
    min_d, max_d = depth_map.min(), depth_map.max()
    depth_norm = (depth_map - min_d) / (max_d - min_d + 1e-8)
    # depth_norm = 1.0 - (depth_map - min_d) / (max_d - min_d + 1e-8)
    
    return depth_norm


class JointTransform:
    def __init__(self, img_size=224, img_magnify=256):
        self.img_size = img_size
        self.img_magnify = img_magnify
        self.color_jitter = transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
        self.normalize = transforms.Normalize(np.array([0.5071, 0.4866, 0.4409]),
                                 np.array([0.2009, 0.1984, 0.2023]))  # Differs from ImageNet standard!
        self.normalize_depth = transforms.Normalize(mean=(0.5,), std=(0.25,))  # 单通道

    def __call__(self, image: Image.Image, depth: Image.Image):
        # 统一 resize
        image = TF.resize(image, [self.img_magnify, self.img_magnify])
        depth = TF.resize(depth, [self.img_magnify, self.img_magnify])

        image = TF.center_crop(image, self.img_size)
        depth = TF.center_crop(depth, self.img_size)

        # 转成 tensor
        image = TF.to_tensor(image)      # [3, H, W], float
        depth = TF.to_tensor(depth)      # [1, H, W], float（若原 depth 是灰度）

        # 归一化图像
        image = self.normalize(image)
        depth = self.normalize_depth(depth)

        return image, depth


class DatasetLoader(Dataset):

    def __init__(self, setname, args, train_augmentation=None):
        # ==========================================================================================
        self.depth_npy_path = args.depth_npy_path
        DATASET_DIR = os.path.join(args.data_path, 'cifar_fs')
        # Set the path according to train, val and test
        if setname == 'train':
            THE_PATH = osp.join(DATASET_DIR, 'train')
            label_list = os.listdir(THE_PATH)
        elif setname == 'test':
            THE_PATH = osp.join(DATASET_DIR, 'test')
            label_list = os.listdir(THE_PATH)
        elif setname == 'val':
            THE_PATH = osp.join(DATASET_DIR, 'val')
            label_list = os.listdir(THE_PATH)
        else:
            raise ValueError('Incorrect set name. Please check!')

        data = []
        label = []
        folders = [osp.join(THE_PATH, label) for label in label_list if os.path.isdir(osp.join(THE_PATH, label))]

        # Get the images' paths and labels
        for idx, this_folder in enumerate(folders):
            this_folder_images = os.listdir(this_folder)
            for image_path in this_folder_images:
                data.append(osp.join(this_folder, image_path))
                label.append(idx)

        self.data = data
        self.label = label
        self.num_class = len(set(label))
        
        # ==========================================================================================
        if (setname == 'val' or setname == 'test' or setname == 'train') and train_augmentation is None:
            self.img_size = args.image_size
            if self.img_size == 84:
                img_magnify = 92
            elif self.img_size == 224:
                img_magnify = 256
            else:
                raise ValueError('Image size not supported at the moment.')
            self.joint_transform = JointTransform(img_size=self.img_size, img_magnify=img_magnify)
            self.train_aug = False
        elif setname == 'train' and train_augmentation is not None:
            self.joint_transform = train_augmentation
            self.train_aug = True
        else:
            raise ValueError("Set name or train augmentation corrupt. Please check!")
        # ==========================================================================================
        
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        data, label = self.data[i], self.label[i]
        unique_class = data.split("/")[-2]
        data_prefix = data.split("/")[-1].split(".")[0]  # 'n0153282900000005.jpg' -> 'n0153282900000005'
        depth = torch.from_numpy(np.load(f"{self.depth_npy_path}/{unique_class}_{data_prefix}.npy"))  # HxW raw depth map in numpy
        depth_norm = normalize_depth(depth.unsqueeze(0)) # [224, 224]
        depth_img = TF.to_pil_image(depth_norm.squeeze(0))  # 转为 PIL.Image 用于 joint transform

        image = Image.open(data).convert('RGB')  # PIL image
        if self.train_aug:
            image = self.joint_transform(image, depth_img)
        else:
            image, depth = self.joint_transform(image, depth_img)  # 两个 tensor: [3, H, W], [1, H, W]
            # 拼接通道维度：[4, H, W]
            image = torch.cat([image, depth], dim=0)
        return image, label

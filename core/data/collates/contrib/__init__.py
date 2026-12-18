# -*- coding: utf-8 -*-
from .autoaugment import ImageNetPolicy
from .cutout import Cutout
from .randaugment import RandAugment
from torchvision import transforms
import random
import random
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
import torch



class JointTransform:
    def __init__(self, config, mode, MEAN, STD):
        self.config = config
        self.mode = mode
        self.MEAN = MEAN
        self.STD = STD
        self.img_size = config["image_size"]
        if self.img_size == 224:
            self.img_magnify = 256
        elif self.img_size == 84:
            self.img_magnify = 96
            
        self.augment = config["augment"]

        self.color_jitter = transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
        self.normalize = transforms.Normalize(mean=self.MEAN,
                                              std=self.STD)
        self.normalize_depth = transforms.Normalize(mean=(0.5,), std=(0.25,))
        
        
        if "augment_method" in self.config and self.config["augment_method"] == "AutoAugment" and self.mode == "train":
            self.ImageNetPolicy = ImageNetPolicy()
        elif "augment_method" in self.config and self.config["augment_method"] == "Cutout" and self.mode == "train":
            self.Cutout = Cutout()
        elif "augment_method" in self.config and self.config["augment_method"] == "RandAugment" and self.mode == "train":
            self.RandAugment = RandAugment()
        elif "augment_method" in self.config and self.config["augment_method"] == "MTLAugment" and self.mode == "train":
            self.MTLAugment = transforms.CenterCrop(80)


    def __call__(self, image, depth):
    
        image = TF.resize(image, [self.img_magnify, self.img_magnify])
        depth = TF.resize(depth, [self.img_magnify, self.img_magnify])
            
        if self.mode == "train" and self.config["augment"]:

            i, j, h, w = transforms.RandomCrop.get_params(image, output_size=(self.img_size, self.img_size))
            image = TF.crop(image, i, j, h, w)
            depth = TF.crop(depth, i, j, h, w)

            image = self.color_jitter(image)

            if random.random() > 0.5:
                image = TF.hflip(image)
                depth = TF.hflip(depth)

            if "augment_method" in self.config and self.config["augment_method"] == "AutoAugment":
                image = self.ImageNetPolicy(image)
            elif "augment_method" in self.config and self.config["augment_method"] == "Cutout":
                image = self.Cutout(image)
            elif "augment_method" in self.config and self.config["augment_method"] == "RandAugment":
                image = self.RandAugment(image)
            elif "augment_method" in self.config and self.config["augment_method"] == "MTLAugment":  
                image = self.MTLAugment(image)
                
        else:
            image = TF.center_crop(image, self.img_size)
            depth = TF.center_crop(depth, self.img_size)

        image = TF.to_tensor(image)      # [3, H, W]
        depth = TF.to_tensor(depth)      # [1, H, W]

        depth_map = depth.clone()

        image = self.normalize(image)
        depth = self.normalize_depth(depth)
        RGB_D = torch.cat([image, depth], dim=0)

        return RGB_D, depth_map
    
    
    
    
def get_augment_method(
    config,
    mode,
    MEAN,
    STD,
):
    """Return the corresponding augmentation method according to the setting.

    + Use `ColorJitter` and `RandomHorizontalFlip` when not setting `augment_method` or using `NormalAug`.
    + Use `ImageNetPolicy()`when using `AutoAugment`.
    + Use `Cutout()`when using `Cutout`.
    + Use `RandAugment()`when using `RandAugment`.
    + Use `CenterCrop` and `RandomHorizontalFlip` when using `AutoAugment`.
    + Users can add their own augment method in this function.

    Args:
        config (dict): A LFS setting dict
        mode (str): mode in train/test/val

    Returns:
        list: A list of specific transforms.
    """
    trsm = JointTransform(config, mode, MEAN, STD)


    return trsm



def get_mean_std(
    config,
    mode,
):
    """Return the corresponding mean and std according to the setting.


    Args:
        config (dict): A LFS setting dict
        mode (str): mode in train/test/val

    Returns:
        list: A list of specific transforms.
        
    """

    # MEAN = [120.39586422 / 255.0, 115.59361427 / 255.0, 104.54012653 / 255.0]
    # STD = [70.68188272 / 255.0, 68.27635443 / 255.0, 72.54505529 / 255.0]
    
    MEAN= [0.485, 0.456, 0.406]
    STD=[0.229, 0.224, 0.225]
    
    if config["data_name"] == "Cifar_FS":
        MEAN = [0.5071, 0.4866, 0.4409]
        STD = [0.2009, 0.1984, 0.2023]
    
    return MEAN, STD
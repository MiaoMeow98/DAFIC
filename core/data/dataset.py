# -*- coding: utf-8 -*-
import csv
import os
import pickle
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF



def pil_loader(path):
    # open path as file to avoid ResourceWarning
    # (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, "rb") as f:
        with Image.open(f) as img:
            return img.convert("RGB")


def accimage_loader(path):
    import accimage

    try:
        return accimage.Image(path)
    except IOError:
        # potentially a decoding problem, fall back to PIL.Image
        return pil_loader(path)


def gray_loader(path):
    with open(path, "rb") as f:
        with Image.open(f) as img:
            return img.convert("P")


def default_loader(path):
    from torchvision import get_image_backend

    if get_image_backend() == "accimage":
        return accimage_loader(path)
    else:
        return pil_loader(path)



class GeneralDataset(Dataset):
    """
    A general dataset class.
    """

    def __init__(
        self,
        mode="train",
        loader=default_loader,
        trfms=None,
        config=None,
    ):
        """Initializing `GeneralDataset`.

        Args:
            data_root (str, optional): A CSV file with (file_name, label) records. Defaults to "".
            mode (str, optional): model mode in train/test/val. Defaults to "train".
            loader (fn, optional): specific which loader to use(see line 10-40 in this file). Defaults to default_loader.
            use_memory (bool, optional): option to use memory cache to accelerate reading. Defaults to True.
            trfms (list, optional): A transform list (in LFS, its useless). Defaults to None.
        """
        super(GeneralDataset, self).__init__()
        assert mode in [
            "train",
            "val",
            "test",
        ], "mode must be in ['train', 'val', 'test']"

        self.data_root = config["data_root"]
        self.mode = mode
        self.loader = loader
        self.use_memory = config["use_memory"]
        self.trfms = trfms
        self.config = config
        
        # ====================================== depth =========================================
        if config["data_name"] in ["miniImageNet", "Cifar_FS", "FC100", "CUB", "StanfordCars"]:
            self.depth_npy_path = config["depth_npy_path"]
        elif config["data_name"] == "tieredImageNet":
            self.depth_npy_path = f"{config['depth_npy_path']}/depth_npy_{self.mode}"
        # =======================================================================================

        if self.use_memory:
            cache_path = os.path.join(self.data_root, "{}.pth".format(mode))
            (
                self.data_list,
                self.label_list,
                self.class_label_dict,
            ) = self._load_cache(cache_path)
        else:
            (
                self.data_list,
                self.label_list,
                self.class_label_dict,
            ) = self._generate_data_list()

        self.label_num = len(self.class_label_dict)
        self.length = len(self.data_list)
    

        print(
            "load {} {} image with {} label.".format(self.length, mode, self.label_num)
        )


    def _generate_data_list(self):
        """Parse a CSV file to a data list(image_name), a label list(corresponding to the data list) and a class-label dict.

        Returns:
            tuple: A tuple of (data list, label list, class-label dict)
        """
        # self.mode = "train" / "val" / "test"
        
        data_list = []
        label_list = []
        class_label_dict = {}
        
        if self.config["data_name"] in ["miniImageNet", "tieredImageNet", "CUB", "StanfordCars"]:
            
            meta_csv = os.path.join(self.data_root, "{}.csv".format(self.mode))

            data_list = []
            label_list = []
            class_label_dict = dict()
            with open(meta_csv) as f_csv:
                f_train = csv.reader(f_csv, delimiter=",")
                for row in f_train:
                    if f_train.line_num == 1:
                        continue
                    image_name, image_class = row
                    if image_class not in class_label_dict:
                        class_label_dict[image_class] = len(class_label_dict)
                    image_label = class_label_dict[image_class]
                    data_list.append(os.path.join(self.data_root, "images", image_name))
                    label_list.append(image_label)

        elif self.config["data_name"] in ["Cifar_FS", "FC100"]:
            THE_PATH = os.path.join(self.data_root, self.mode)
            label_names = sorted([d for d in os.listdir(THE_PATH) if os.path.isdir(os.path.join(THE_PATH, d))]) 
            class_label_dict = {label: iid for iid, label in enumerate(label_names)} 

            for label, iid in class_label_dict.items():
                this_folder = os.path.join(THE_PATH, label)
                for image_path in os.listdir(this_folder):
                    data_list.append(os.path.join(this_folder, image_path))
                    label_list.append(iid)
                    
        return data_list, label_list, class_label_dict
    
    
    def _load_cache(self, cache_path):
        """Load a pickle cache from saved file.(when use_memory option is True)

        Args:
            cache_path (str): The path to the pickle file.

        Returns:
            tuple: A tuple of (data list, label list, class-label dict)
        """
        if os.path.exists(cache_path):
            print("load cache from {}...".format(cache_path))
            with open(cache_path, "rb") as fin:
                data_list, label_list, class_label_dict = pickle.load(fin)
        else:
            print("dump the cache to {}, please wait...".format(cache_path))
            data_list, label_list, class_label_dict = self._save_cache(cache_path)

        return data_list, label_list, class_label_dict

    def _save_cache(self, cache_path):
        """Save a pickle cache to the disk.

        Args:
            cache_path (str): The path to the pickle file.

        Returns:
            tuple: A tuple of (data list, label list, class-label dict)
        """
        data_list, label_list, class_label_dict = self._generate_data_list()
        data_list = [
            self.loader(os.path.join(self.data_root, "images", path))
            for path in data_list
        ]

        with open(cache_path, "wb") as fout:
            pickle.dump((data_list, label_list, class_label_dict), fout)
        return data_list, label_list, class_label_dict
    
    def normalize_depth(self, depth_map):

        assert depth_map.ndim == 3 and depth_map.shape[0] == 1, "Expected depth map of shape [1, H, W]"

        min_d, max_d = depth_map.min(), depth_map.max()
        depth_norm = (depth_map - min_d) / (max_d - min_d + 1e-8)
        
        return depth_norm

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """Return a PyTorch like dataset item of (data, label) tuple.

        Args:
            idx (int): The __getitem__ id.

        Returns:
            tuple: A tuple of (image, label)
        """
        
        if self.use_memory:
            print("No support for use memory")
        else:
            image_path = self.data_list[idx]
            data = self.loader(image_path)
            
        if self.config["data_name"] == "Cifar_FS":
            unique_class = image_path.split("/")[-2]
            data_prefix = image_path.split("/")[-1].split(".")[0] 
            depth = torch.from_numpy(np.load(f"{self.depth_npy_path}/{unique_class}_{data_prefix}.npy"))  # HxW raw depth map in numpy
        else:
            data_prefix = image_path.split("/")[-1].split(".")[0]
            depth = torch.from_numpy(np.load(f"{self.depth_npy_path}/{data_prefix}.npy"))  # HxW raw depth map in numpy
        depth_norm = self.normalize_depth(depth.unsqueeze(0)) # [224, 224]
        depth_img = TF.to_pil_image(depth_norm.squeeze(0))
         
        if self.trfms is not None:
            data = self.trfms(data)
        label = self.label_list[idx]

        return data, label, depth_img
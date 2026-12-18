import cv2
import torch
import numpy as np
from depth_anything_v2.dpt import DepthAnythingV2
import matplotlib
from PIL import Image
import os
import torch
import os.path as osp
from PIL import Image
from tqdm import tqdm
import numpy as np
import numpy as np
from scipy import signal
import torch
import gc
import argparse


def depth_anything_V2_onlysave_depth_map(save_folder_path, model, image_name, image_path):

    already_save_path = f"{save_folder_path}/{image_name}.npy"
    if osp.exists(already_save_path):
        print(f'{already_save_path} already exists!')
        return
    else:
        raw_img = cv2.imread(image_path)
        depth, _ = model.infer_image(raw_img)
        depth = depth.detach().cpu().numpy().astype(np.float32) 
        np.save(f"{save_folder_path}/{image_name}.npy", depth)
        print(f'{image_path} is converted into depth npy')
        torch.cuda.empty_cache()
        gc.collect()
    

def parse_csv(csv_path, IMAGE_PATH, setname):
    lines = [x.strip() for x in open(csv_path, 'r').readlines()][1:]

    data = []
    label = []
    lb = -1
    wnids = []
    names = []
    for l in tqdm(lines, ncols=64):
        name, wnid = l.split(',')
        names.append(name.split('.')[0]) 
        path = osp.join(IMAGE_PATH, name)
        if wnid not in wnids:
            wnids.append(wnid)
            lb += 1
        data.append( path )
        label.append(lb)

    return data, label, names
    
if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, required=True)
    parser.add_argument('--setname', type=str, required=True)
    parser.add_argument('--weights_path', type=str, required=True)
    args = parser.parse_args()

    SAVE_PATH = args.save_path
    # for setname in ['train']:
    # ==========================================================================================
    setname = args.setname
    ROOT_PATH = os.path.join('/tmp/tiered_imagenet')
    IMAGE_PATH = osp.join(ROOT_PATH, 'images')
    csv_path = osp.join(ROOT_PATH, setname + '.csv')
    img_path_list, _, names= parse_csv(csv_path, IMAGE_PATH, setname)
    # =========================================================================================================
    Save_folder = SAVE_PATH

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }

    encoder = 'vitl' # or 'vits', 'vitb', 'vitg'

    model = DepthAnythingV2(**model_configs[encoder])
    model.load_state_dict(torch.load(f'{args.weights_path}/depth_anything_v2_{encoder}.pth', map_location='cpu'))
    model = model.to(DEVICE).eval()

    for i in range(len(img_path_list)):
        depth_anything_V2_onlysave_depth_map(Save_folder, model, names[i], img_path_list[i])
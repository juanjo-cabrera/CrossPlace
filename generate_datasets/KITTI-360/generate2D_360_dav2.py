# Step 2/7 — Depth branch, camera side (paper Sec. 3.1.2, Fig. 4).
#
#   panorama -> Depth Anything V2 Large (relative inverse depth) -> [0, 255] -> crop to the LiDAR
#   vertical FOV (64 x 1024) -> LaMa inpainting of the ego-vehicle (car_mask.pkl) -> [0, 255]
#   -> invert (255 - x) -> power p = 5 -> [0, 255]
#
# car_mask.pkl is the fixed ego-vehicle mask of the 64 x 1024 crop, in the orientation of the
# panoramas produced by step 1; car_mask.png is the same mask for visual inspection.
#
# Input : <seq>/equirectangular_image/data_rgb/*.jpeg            (step 1)
# Output: <seq>/equirectangular_dav2_inpainted/data_rgb/*.jpeg   (inpainted, inverted)
#         <seq>/equirectangular_dav2_powered/data_rgb/*.jpeg     <- depth branch, 2D input
#
# Usage:  python generate_datasets/KITTI-360/generate2D_360_dav2.py [--sequences 0000 ...]
import argparse
import os
import pickle
import sys

import cv2
import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from gen_config import PARAMS  # noqa: E402
from utils import load_lama_model, inpaint_with_lama, reduce_fov  # noqa: E402

sys.path.append(PARAMS.depth_anything_v2_path)
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

LIDAR_V_FOV = (-24.9, 2.0)
LIDAR_H_FOV = (-180, 180)


def normalize_uint8(x):
    x = x.astype(np.float32)
    return ((x - x.min()) / (x.max() - x.min()) * 255.0).astype(np.uint8)


def process_image(image, lama_model, depth_model, car_mask):
    depth = normalize_uint8(depth_model.infer_image(image))                  # HxW, near = bright
    depth = reduce_fov(depth, LIDAR_V_FOV, LIDAR_H_FOV, lidar_v_resolution=0.4, lidar_h_resolution=0.35)
    depth[car_mask] = 0
    depth = inpaint_with_lama(lama_model, depth, car_mask.astype(np.uint8))[:, :, 0]
    inpainted = 255.0 - normalize_uint8(depth)                               # near = dark (as LiDAR range)
    powered = inpainted ** 5
    powered = powered / powered.max() * 255.0
    return inpainted.astype(np.uint8), powered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequences', nargs='*', default=None)
    args = ap.parse_args()

    device = PARAMS.cuda_device if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    with open(os.path.join(current_dir, 'car_mask.pkl'), 'rb') as f:
        car_mask = pickle.load(f)
    lama_model = load_lama_model(os.path.join(PARAMS.lama_path, 'big-lama/config.yaml'),
                                 os.path.join(PARAMS.lama_path, 'big-lama/models/best.ckpt'))
    depth_model = DepthAnythingV2(encoder='vitl', features=256, out_channels=[256, 512, 1024, 1024])
    depth_model.load_state_dict(torch.load(os.path.join(PARAMS.depth_anything_v2_path, 'depth_anything_v2_vitl.pth'),
                                           map_location='cpu'))
    depth_model.eval().to(device)

    base_dir = os.path.join(PARAMS.dataset_folder, 'data_2d_raw')
    for sequence_folder in sorted(os.listdir(base_dir)):
        if args.sequences and sequence_folder.split('_')[-2] not in args.sequences:
            continue
        seq_path = os.path.join(base_dir, sequence_folder)
        in_dir = os.path.join(seq_path, 'equirectangular_image', 'data_rgb')
        if not os.path.isdir(in_dir):
            continue
        out_inp = os.path.join(seq_path, 'equirectangular_dav2_inpainted', 'data_rgb')
        out_pow = os.path.join(seq_path, 'equirectangular_dav2_powered', 'data_rgb')
        os.makedirs(out_inp, exist_ok=True)
        os.makedirs(out_pow, exist_ok=True)
        print(f'=== {sequence_folder} ===', flush=True)
        for name in sorted(os.listdir(in_dir)):
            if os.path.exists(os.path.join(out_pow, name)):
                continue
            inpainted, powered = process_image(cv2.imread(os.path.join(in_dir, name)), lama_model,
                                               depth_model, car_mask)
            cv2.imwrite(os.path.join(out_inp, name), inpainted)
            cv2.imwrite(os.path.join(out_pow, name), powered)


if __name__ == '__main__':
    main()

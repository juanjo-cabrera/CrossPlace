# Step 3/7 — Intensity branch, camera side (paper Sec. 3.1.1, Fig. 3).
#
#   panorama -> crop to the LiDAR vertical FOV (64 x 1024, colour) -> LaMa inpainting of the
#   ego-vehicle (car_mask.pkl). The CrossPlace data loader converts it to grayscale.
#
# As in the original pipeline, the crop goes through one JPEG encode/decode (q=95) before the
# inpainting (it used to be stored as an intermediate equirectangular_image_cropped folder).
#
# Input : <seq>/equirectangular_image/data_rgb/*.jpeg                   (step 1)
# Output: <seq>/equirectangular_image_cropped_inpainted/data_rgb/*.jpeg <- intensity branch, 2D input
#
# Usage:  python generate_datasets/KITTI-360/generate2D_360_inpaint_car.py [--sequences 0000 ...]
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

LIDAR_V_FOV = (-24.9, 2.0)
LIDAR_H_FOV = (-180, 180)


def process_image(image, lama_model, car_mask):
    crop = reduce_fov(image, LIDAR_V_FOV, LIDAR_H_FOV, lidar_v_resolution=0.4, lidar_h_resolution=0.35)
    crop = cv2.imdecode(cv2.imencode('.jpeg', crop)[1], cv2.IMREAD_UNCHANGED)
    crop[car_mask] = 0
    inpainted = inpaint_with_lama(lama_model, crop, car_mask.astype(np.uint8))
    # inpaint_with_lama returns the channels swapped (it assumes RGB input): swap them back
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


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

    base_dir = os.path.join(PARAMS.dataset_folder, 'data_2d_raw')
    for sequence_folder in sorted(os.listdir(base_dir)):
        if args.sequences and sequence_folder.split('_')[-2] not in args.sequences:
            continue
        in_dir = os.path.join(base_dir, sequence_folder, 'equirectangular_image', 'data_rgb')
        if not os.path.isdir(in_dir):
            continue
        out_dir = os.path.join(base_dir, sequence_folder, 'equirectangular_image_cropped_inpainted', 'data_rgb')
        os.makedirs(out_dir, exist_ok=True)
        print(f'=== {sequence_folder} ===', flush=True)
        for name in sorted(os.listdir(in_dir)):
            out_path = os.path.join(out_dir, name)
            if not os.path.exists(out_path):
                cv2.imwrite(out_path, process_image(cv2.imread(os.path.join(in_dir, name)), lama_model, car_mask))


if __name__ == '__main__':
    main()

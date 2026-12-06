# Step 7/7 — Semantic branch, LiDAR side (paper Sec. 3.2.3, Fig. 8, Table 2). Needs MinkowskiEngine.
#
#   Velodyne scan -> MinkUNet34C (SemanticKITTI classes, voxel 0.05 m) -> unified CrossPlace label
#   set (unified_labels.py) -> spherical colour image (64 x 1024) -> vertical interpolation of
#   empty pixels (gaps <= 5 px) -> pixels of the ego-vehicle (lidar_car_mask.png) set to "road".
#
# lidar_car_mask.png marks the pixels that are never hit by the LiDAR because the vehicle body
# occludes them. It was computed once from the first 1001 scans of sequence 0000 with
# utils.get_range_projection_mask (AND of the empty-pixel masks, 25x25 closing, 5x5 dilation)
# and is the same for every sequence.
#
# Colours follow the same on-disk convention as step 4 (palette RGB written by cv2.imwrite).
#
# Input : <seq>/velodyne_points/data/*.bin
# Output: <seq>/velodyne_spherical_semantics_MinkUNet_vertically_car_inpainted/data/*.jpeg
#                                                                   <- semantic branch, 3D input
#
# Usage:  python generate_datasets/KITTI-360/generate3D_360depth_semantics_MinkUNet.py [--sequences ...]
import argparse
import os
import sys

import cv2
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from gen_config import PARAMS  # noqa: E402
from utils import get_lidar_semantic_images_MinkUNet  # noqa: E402
from unified_labels import get_unified_palette  # noqa: E402

sys.path.append(PARAMS.minkunet_path)
from MinkUtrav.minkunet_vanilla import MinkUNet34C  # noqa: E402

VOXEL_SIZE = 0.05
N_CLASSES = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequences', nargs='*', default=None)
    args = ap.parse_args()

    device = PARAMS.cuda_device if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    model = MinkUNet34C(4, N_CLASSES).to(device)
    model.load_state_dict(torch.load(PARAMS.minkunet_weights_path, map_location=device)['model_state_dict'])
    model.eval()
    palette = get_unified_palette()
    car_mask = cv2.imread(os.path.join(current_dir, 'lidar_car_mask.png'), cv2.IMREAD_GRAYSCALE) > 127

    base_dir = os.path.join(PARAMS.dataset_folder, 'data_3d_raw')
    for sequence_folder in sorted(os.listdir(base_dir)):
        if args.sequences and sequence_folder.split('_')[-2] not in args.sequences:
            continue
        in_dir = os.path.join(base_dir, sequence_folder, 'velodyne_points', 'data')
        if not os.path.isdir(in_dir):
            continue
        out_dir = os.path.join(base_dir, sequence_folder,
                               'velodyne_spherical_semantics_MinkUNet_vertically_car_inpainted', 'data')
        os.makedirs(out_dir, exist_ok=True)
        seq = int(sequence_folder.split('_')[-2])
        print(f'=== {sequence_folder} ===', flush=True)
        for name in sorted(os.listdir(in_dir)):
            frame = int(name.split('.')[0])
            out_path = os.path.join(out_dir, '%010d.jpeg' % frame)
            if not os.path.exists(out_path):
                _, _, semantic = get_lidar_semantic_images_MinkUNet(seq, frame, PARAMS.dataset_folder, device,
                                                                    model, VOXEL_SIZE, palette, car_mask)
                cv2.imwrite(out_path, semantic)


if __name__ == '__main__':
    main()

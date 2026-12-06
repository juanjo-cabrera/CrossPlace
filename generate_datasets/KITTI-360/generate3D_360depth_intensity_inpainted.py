# Step 6/7 — Intensity branch, LiDAR side (paper Sec. 3.2.1, Fig. 6).
#
#   Velodyne scan -> spherical remission image (64 x 1024) -> [0, 255] -> vertical interpolation
#   of empty pixels (gaps <= 3 px); pixels that stay empty are set to 0.
#   The ego-vehicle is NOT inpainted: Table 7 of the paper shows that LiDAR-side inpainting
#   hurts the intensity branch, so the released model uses interpolation only.
#
# Input : <seq>/velodyne_points/data/*.bin
# Output: <seq>/velodyne_remission_vertical_inpainted/data/*.jpeg   <- intensity branch, 3D input
#
# Usage:  python generate_datasets/KITTI-360/generate3D_360depth_intensity_inpainted.py [--sequences ...]
import argparse
import os
import sys

import cv2
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from gen_config import PARAMS  # noqa: E402
from utils import get_pointcloud, do_range_projection_init_nan, pad_vertical_gaps_nan  # noqa: E402


def remission_image(seq, frame):
    _, pcd_with_intensity = get_pointcloud(seq, frame, PARAMS.dataset_folder)
    _, _, remission = do_range_projection_init_nan(pcd_with_intensity)
    remission = (remission - np.nanmin(remission)) / (np.nanmax(remission) - np.nanmin(remission)) * 255.0
    remission = pad_vertical_gaps_nan(remission, max_gap=3)
    remission[np.isnan(remission)] = 0.0
    return remission.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequences', nargs='*', default=None)
    args = ap.parse_args()

    base_dir = os.path.join(PARAMS.dataset_folder, 'data_3d_raw')
    for sequence_folder in sorted(os.listdir(base_dir)):
        if args.sequences and sequence_folder.split('_')[-2] not in args.sequences:
            continue
        in_dir = os.path.join(base_dir, sequence_folder, 'velodyne_points', 'data')
        if not os.path.isdir(in_dir):
            continue
        out_dir = os.path.join(base_dir, sequence_folder, 'velodyne_remission_vertical_inpainted', 'data')
        os.makedirs(out_dir, exist_ok=True)
        seq = int(sequence_folder.split('_')[-2])
        print(f'=== {sequence_folder} ===', flush=True)
        for name in sorted(os.listdir(in_dir)):
            frame = int(name.split('.')[0])
            out_path = os.path.join(out_dir, '%010d.jpeg' % frame)
            if not os.path.exists(out_path):
                cv2.imwrite(out_path, remission_image(seq, frame))


if __name__ == '__main__':
    main()

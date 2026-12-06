# Step 5/7 — Depth branch, LiDAR side (paper Sec. 3.2.2, Fig. 7, Table 1).
#
#   Velodyne scan -> spherical range image (64 x 1024; phi = -atan2(y, x), so the left half of the
#   image is the left side of the vehicle) -> vertical interpolation of empty pixels (gaps <= 5 px)
#   -> [0, 255]. No ego-vehicle inpainting (paper Table 8).
#
# Input : <seq>/velodyne_points/data/*.bin
# Output: <seq>/velodyne_spherical_vertical_inpainted/data/*.jpeg   <- depth branch, 3D input
#
# Usage:  python generate_datasets/KITTI-360/generate3D_360depth_vertical_inpainted.py [--sequences ...]
import argparse
import os
import sys

import cv2

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from gen_config import PARAMS  # noqa: E402
from utils import get_lidar_intensity_inpainted_images  # noqa: E402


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
        out_dir = os.path.join(base_dir, sequence_folder, 'velodyne_spherical_vertical_inpainted', 'data')
        os.makedirs(out_dir, exist_ok=True)
        seq = int(sequence_folder.split('_')[-2])
        print(f'=== {sequence_folder} ===', flush=True)
        for name in sorted(os.listdir(in_dir)):
            frame = int(name.split('.')[0])
            out_path = os.path.join(out_dir, '%010d.jpeg' % frame)
            if not os.path.exists(out_path):
                depth, _ = get_lidar_intensity_inpainted_images(seq, frame, PARAMS.dataset_folder, None)
                cv2.imwrite(out_path, depth)


if __name__ == '__main__':
    main()

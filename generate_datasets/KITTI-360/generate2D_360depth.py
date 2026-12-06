# Step 1/7 — 360° equirectangular panoramas from the two KITTI-360 fisheye cameras.
#
# image_02 and image_03 are projected to the unit sphere with the Mei & Rives camera model and
# stitched with the polynomial transform of Flores et al. (2024) (tform2D_T1.pkl).
#
# The stitched panorama is flipped horizontally so that its orientation matches the real scene
# and the LiDAR spherical projection (whose left half is the left side of the vehicle).
#
# Input : <seq>/image_02/data_rgb/*.png, <seq>/image_03/data_rgb/*.png, calibration/, data_poses/
# Output: <seq>/equirectangular_image/data_rgb/%010d.jpeg   (4096 x 2048, JPEG q=95)
#
# Usage:  python generate_datasets/KITTI-360/generate2D_360depth.py [--sequences 0000 0002 ...]
import argparse
import os
import pickle
import sys

import cv2

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from gen_config import PARAMS  # noqa: E402
from generation360view import SequenceStitcher  # noqa: E402


def process_sequence(sequence_path, poly, max_frames=None):
    seq = int(os.path.basename(sequence_path).split('_')[-2])
    out_dir = os.path.join(sequence_path, 'equirectangular_image', 'data_rgb')
    os.makedirs(out_dir, exist_ok=True)
    available = {}
    for cam in ('image_02', 'image_03'):
        available[cam] = {int(f.split('.')[0]) for f in os.listdir(os.path.join(sequence_path, cam, 'data_rgb'))}

    # Built once per sequence: calibration and spherical projection geometry are constant.
    stitcher = SequenceStitcher(seq, PARAMS.dataset_folder, poly=poly)
    done = 0
    for i, frame in enumerate(stitcher.camera_2.frames.astype(int)):  # frames with a pose
        if frame not in available['image_02'] or frame not in available['image_03']:
            continue
        out_path = os.path.join(out_dir, '%010d.jpeg' % frame)
        if os.path.exists(out_path):
            continue
        panorama = stitcher.stitch_frame(i)
        panorama = cv2.flip(panorama, 1)  # same orientation as the LiDAR projection (see header)
        cv2.imwrite(out_path, panorama, [cv2.IMWRITE_JPEG_QUALITY, 95])
        done += 1
        if done % 100 == 0:
            print(f'  {done} panoramas written', flush=True)
        if max_frames is not None and done >= max_frames:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequences', nargs='*', default=None, help='e.g. 0000 0002 (default: all)')
    ap.add_argument('--max-frames', type=int, default=None, help='debug: stop after N frames per sequence')
    args = ap.parse_args()

    with open(os.path.join(current_dir, 'tform2D_T1.pkl'), 'rb') as f:
        poly = pickle.load(f)

    base_dir = os.path.join(PARAMS.dataset_folder, 'data_2d_raw')
    for sequence_folder in sorted(os.listdir(base_dir)):
        if args.sequences and sequence_folder.split('_')[-2] not in args.sequences:
            continue
        print(f'=== {sequence_folder} ===', flush=True)
        process_sequence(os.path.join(base_dir, sequence_folder), poly, args.max_frames)


if __name__ == '__main__':
    main()

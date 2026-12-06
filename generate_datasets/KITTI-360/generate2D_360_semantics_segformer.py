# Step 4/7 — Semantic branch, camera side (paper Sec. 3.1.3, Fig. 5, Table 2).
#
#   panorama -> SegFormer-B5 (Cityscapes) at full resolution -> unified CrossPlace label set
#   (unified_labels.py) -> ego-vehicle pixels set to "road" (equi_car_mask.png) -> colour map
#   -> crop to the LiDAR vertical FOV (64 x 1024)
#
# Colour maps are built with the RGB palette of unified_labels.py and written with cv2.imwrite,
# i.e. stored with R and B swapped on disk. The LiDAR semantic images (step 7) follow the exact
# same convention, so both modalities share the same colours.
#
# Input : <seq>/equirectangular_image/data_rgb/*.jpeg                       (step 1)
# Output: <seq>/equirectangular_segformer_semantic_cropped/data_rgb/*.jpeg  <- semantic branch, 2D input
#         (--save-full also writes the 2048 x 4096 map to equirectangular_segformer_semantic/)
#
# Usage:  python generate_datasets/KITTI-360/generate2D_360_semantics_segformer.py [--sequences ...]
import argparse
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from gen_config import PARAMS  # noqa: E402
from utils import reduce_fov  # noqa: E402
from unified_labels import map_to_unified, get_unified_palette  # noqa: E402

LIDAR_V_FOV = (-24.9, 2.0)
LIDAR_H_FOV = (-180, 180)
SEGFORMER = 'nvidia/segformer-b5-finetuned-cityscapes-1024-1024'


def segment_image(image_path, model, processor, car_mask, palette, device):
    image = Image.open(image_path)
    inputs = processor(images=image, return_tensors='pt').to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(logits.detach().cpu(), size=image.size[::-1],
                                             mode='bilinear', align_corners=False)
    unified = map_to_unified(logits.argmax(1).numpy()[0], dataset='cityscapes')
    unified[car_mask] = 0  # ego-vehicle -> road
    color_map = np.zeros((*unified.shape, 3), dtype=np.uint8)
    for idx, color in enumerate(palette):
        color_map[unified == idx] = color
    cropped = reduce_fov(color_map, LIDAR_V_FOV, LIDAR_H_FOV, lidar_v_resolution=0.4, lidar_h_resolution=0.35)
    return color_map, cropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequences', nargs='*', default=None)
    ap.add_argument('--save-full', action='store_true')
    args = ap.parse_args()

    device = PARAMS.cuda_device if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    car_mask = cv2.imread(os.path.join(current_dir, 'equi_car_mask.png'), cv2.IMREAD_GRAYSCALE) > 127
    processor = SegformerFeatureExtractor.from_pretrained(SEGFORMER)
    model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER).to(device).eval()
    palette = get_unified_palette()

    base_dir = os.path.join(PARAMS.dataset_folder, 'data_2d_raw')
    for sequence_folder in sorted(os.listdir(base_dir)):
        if args.sequences and sequence_folder.split('_')[-2] not in args.sequences:
            continue
        in_dir = os.path.join(base_dir, sequence_folder, 'equirectangular_image', 'data_rgb')
        if not os.path.isdir(in_dir):
            continue
        out_crop = os.path.join(base_dir, sequence_folder, 'equirectangular_segformer_semantic_cropped', 'data_rgb')
        out_full = os.path.join(base_dir, sequence_folder, 'equirectangular_segformer_semantic', 'data_rgb')
        os.makedirs(out_crop, exist_ok=True)
        if args.save_full:
            os.makedirs(out_full, exist_ok=True)
        print(f'=== {sequence_folder} ===', flush=True)
        for name in sorted(os.listdir(in_dir)):
            if os.path.exists(os.path.join(out_crop, name)):
                continue
            full, cropped = segment_image(os.path.join(in_dir, name), model, processor, car_mask, palette, device)
            cv2.imwrite(os.path.join(out_crop, name), cropped)
            if args.save_full:
                cv2.imwrite(os.path.join(out_full, name), full)


if __name__ == '__main__':
    main()

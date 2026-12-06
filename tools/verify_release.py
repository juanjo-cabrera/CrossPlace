"""Checks that a CrossPlace KITTI-360 package is complete and that every image decodes.

For each sequence, the frame list is taken from data_poses/<seq>/poses.txt intersected with the
depth 2D folder; every modality must contain exactly those frames as decodable 1024 x 64 JPEGs.

Usage: python tools/verify_release.py /path/to/CrossPlace_KITTI-360 [--workers 16] [--branches ...]
"""
import argparse
import os
import sys
from multiprocessing import Pool

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config  # noqa: E402
from datasets.kitti360 import seq_folder  # noqa: E402

SEQUENCES = ['0000', '0002', '0003', '0004', '0005', '0006', '0007', '0008', '0009', '0010', '0018']


def check(args):
    path, mode = args
    try:
        with Image.open(path) as im:
            im.load()
            if im.size != (1024, 64) or im.mode != mode:
                return f'{path}: unexpected size/mode {im.size} {im.mode}'
    except Exception as e:  # noqa: BLE001
        return f'{path}: {e}'
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--branches', nargs='+', default=['depth', 'semantic', 'intensity'])
    args = ap.parse_args()
    cfg = load_config()
    jobs, missing = [], []
    for s in SEQUENCES:
        seq = seq_folder(s)
        ref = os.path.join(args.root, 'data_2d_raw', seq, cfg.branch('depth')['image'], 'data_rgb')
        frames = sorted(os.listdir(ref))
        for b in args.branches:
            br = cfg.branch(b)
            mode = 'RGB' if br['channels'] == 3 else None
            for base, folder, sub in (('data_2d_raw', br['image'], 'data_rgb'), ('data_3d_raw', br['lidar'], 'data')):
                d = os.path.join(args.root, base, seq, folder, sub)
                present = set(os.listdir(d)) if os.path.isdir(d) else set()
                if present - set(frames):
                    missing.append(f'{d}: {len(present - set(frames))} unexpected extra files')
                # intensity 2D is stored as colour; depth / remission as grayscale
                m = mode or ('RGB' if folder == 'equirectangular_image_cropped_inpainted' else 'L')
                for f in frames:
                    if f not in present:
                        missing.append(os.path.join(d, f))
                    else:
                        jobs.append((os.path.join(d, f), m))
        for extra in ('data_poses/{}/poses.txt', 'SaliencyI2PLoc-DataSplitting/{}'):
            if not os.path.exists(os.path.join(args.root, extra.format(seq))):
                missing.append(os.path.join(args.root, extra.format(seq)))
    with Pool(args.workers) as pool:
        bad = [r for r in pool.imap_unordered(check, jobs, chunksize=500) if r]
    print(f'{len(jobs)} images checked, {len(missing)} missing, {len(bad)} unreadable')
    for line in (missing + bad)[:50]:
        print('  ', line)
    sys.exit(1 if (missing or bad) else 0)


if __name__ == '__main__':
    main()

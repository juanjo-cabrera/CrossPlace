"""Builds the CrossPlace KITTI-360 release package from the maintainers' original data folders.

* 2D modalities  -> flipped horizontally, so that they have the orientation of the panoramas
  produced by ``generate_datasets/KITTI-360/generate2D_360depth.py``. The flip is done in the JPEG
  DCT domain with ``jpegtran -flip horizontal -perfect`` (1024 and 64 are multiples of the MCU
  size), so no re-compression happens: grayscale images are bit-exact, colour images differ by at
  most +-2 grey levels because of chroma up-sampling.
* 3D modalities  -> copied as they are. These are bit-exact with what
  ``generate_datasets/KITTI-360/generate3D_*.py`` produces.

This script is only needed by the maintainers to rebuild the package; end users download the
package directly (see README.md).

Usage:
    python tools/build_release_from_legacy.py --legacy /path/to/legacy/KITTI-360 \
        --out /path/to/CrossPlace_KITTI-360 [--workers 16]
"""
import argparse
import os
import shutil
import subprocess
from multiprocessing import Pool

SEQUENCES = ['0000', '0002', '0003', '0004', '0005', '0006', '0007', '0008', '0009', '0010', '0018']

# folder names are the same in the original data and in the release
MODALITIES_2D = ['equirectangular_dav2_powered',
                 'equirectangular_segformer_semantic_cropped',
                 'equirectangular_image_cropped_inpainted']
MODALITIES_3D = ['velodyne_spherical_vertical_inpainted',
                 'velodyne_spherical_semantics_MinkUNet_vertically_car_inpainted',
                 'velodyne_remission_vertical_inpainted']
SPLIT_FILES = ['query.csv', 'database.csv', 'query_val.csv', 'database_val.csv']


def seq_name(s):
    return f'2013_05_28_drive_{s}_sync'


def job(args):
    kind, src, dst = args
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return 0
    if kind == 'flip':
        subprocess.run(['jpegtran', '-flip', 'horizontal', '-perfect', '-copy', 'none',
                        '-outfile', dst, src], check=True)
    else:
        shutil.copyfile(src, dst)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--legacy', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    frames_per_seq = {}
    for s in SEQUENCES:
        seq = seq_name(s)
        # frames available in every modality (e.g. the last 26 camera frames of 0018 have no LiDAR scan)
        common = None
        for base, sub, mods in (('data_2d_raw', 'data_rgb', MODALITIES_2D), ('data_3d_raw', 'data', MODALITIES_3D)):
            for m in mods:
                files = {f for f in os.listdir(os.path.join(args.legacy, base, seq, m, sub)) if f.endswith('.jpeg')}
                common = files if common is None else common & files
        frames_per_seq[seq] = sorted(common)

    # Branch-major order (depth, semantic, intensity) so that a branch can be trained as soon as its
    # two folders are complete. Files already present in the output are skipped (resumable).
    jobs = []
    for m2d, m3d in zip(MODALITIES_2D, MODALITIES_3D):
        for kind, base, sub, m in (('flip', 'data_2d_raw', 'data_rgb', m2d), ('copy', 'data_3d_raw', 'data', m3d)):
            for seq, frames in frames_per_seq.items():
                src_dir = os.path.join(args.legacy, base, seq, m, sub)
                dst_dir = os.path.join(args.out, base, seq, m, sub)
                os.makedirs(dst_dir, exist_ok=True)
                existing = {f for f in os.listdir(dst_dir) if os.path.getsize(os.path.join(dst_dir, f)) > 0}
                jobs += [(kind, os.path.join(src_dir, f), os.path.join(dst_dir, f)) for f in frames
                         if f not in existing]

    for s in SEQUENCES:
        seq = seq_name(s)
        frames = frames_per_seq[seq]
        pose_dst = os.path.join(args.out, 'data_poses', seq)
        os.makedirs(pose_dst, exist_ok=True)
        shutil.copyfile(os.path.join(args.legacy, 'data_poses', seq, 'poses.txt'),
                        os.path.join(pose_dst, 'poses.txt'))
        split_dst = os.path.join(args.out, 'SaliencyI2PLoc-DataSplitting', seq)
        os.makedirs(split_dst, exist_ok=True)
        for f in SPLIT_FILES:  # not every sequence has the 4 files (train-only / test-only ones)
            src = os.path.join(args.legacy, 'SaliencyI2PLoc-DataSplitting', seq, f)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(split_dst, f))
        print(f'{seq}: {len(frames)} frames queued', flush=True)

    print(f'{len(jobs)} files to write', flush=True)
    done = 0
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, jobs, chunksize=2000)):
            done += 1
            if done % 20000 == 0:
                print(f'{done}/{len(jobs)}', flush=True)
    print('finished', flush=True)


if __name__ == '__main__':
    main()

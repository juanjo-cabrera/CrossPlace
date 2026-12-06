"""KITTI-360 data splits following the SaliencyI2PLoc protocol (Li et al., 2025).

Every element is an image path *relative to the dataset root* plus its (x, y) position taken
from data_poses/<seq>/poses.txt. A 2D element and a 3D element of the same frame share the
same position, so during training they are positives of each other.

* training / validation tuples: built once per branch and cached under <repo>/splits/
* evaluation sets: built on the fly (they are tiny); ground-truth matches are computed at
  evaluation time for any distance threshold.
"""
import os
import pickle
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

from config import REPO_ROOT
from datasets.base_datasets import TrainingTuple

SPLITS_DIR = os.path.join(REPO_ROOT, 'splits')


def seq_folder(seq: str) -> str:
    return f'2013_05_28_drive_{seq}_sync'


def image_relpath(seq: str, folder: str, frame: int) -> str:
    return os.path.join('data_2d_raw', seq_folder(seq), folder, 'data_rgb', '%010d.jpeg' % frame)


def lidar_relpath(seq: str, folder: str, frame: int) -> str:
    return os.path.join('data_3d_raw', seq_folder(seq), folder, 'data', '%010d.jpeg' % frame)


def load_positions(root: str, seq: str) -> Dict[int, np.ndarray]:
    """frame -> (x, y) world position (translation of the 3x4 pose matrix)."""
    poses = pd.read_csv(os.path.join(root, 'data_poses', seq_folder(seq), 'poses.txt'),
                        header=None, sep=r'\s+').to_numpy()
    xy = poses[:, [4, 8]]
    return {int(f): p for f, p in zip(poses[:, 0], xy)}


def read_split(root: str, seq: str, name: str) -> List[int]:
    """Frames listed in SaliencyI2PLoc-DataSplitting/<seq>/<name>.csv (keys look like '82aaaaaaaa')."""
    df = pd.read_csv(os.path.join(root, 'SaliencyI2PLoc-DataSplitting', seq_folder(seq), name + '.csv'))
    return [int(k.replace('a', '')) for k in df['key']]


# ------------------------------------------------------------------------------------------------
# Training / validation tuples
# ------------------------------------------------------------------------------------------------

def _collect_elements(root, sequences, csv_names, image_folder, lidar_folder):
    files, positions = [], []
    for seq in sequences:
        frames = sorted(sum((read_split(root, seq, n) for n in csv_names), []))
        pos = load_positions(root, seq)
        kept = [f for f in frames
                if os.path.exists(os.path.join(root, image_relpath(seq, image_folder, f)))
                and os.path.exists(os.path.join(root, lidar_relpath(seq, lidar_folder, f)))]
        if len(kept) < len(frames):
            print(f'  {seq_folder(seq)}: {len(frames) - len(kept)} frames skipped (missing 2D or 3D file)')
        # all 2D elements of the sequence, then all 3D elements
        files += [image_relpath(seq, image_folder, f) for f in kept]
        files += [lidar_relpath(seq, lidar_folder, f) for f in kept]
        positions += [pos[f] for f in kept] * 2
    return files, np.asarray(positions, dtype=np.float64)


def build_tuples(files, positions, pos_dist, neg_dist) -> Dict[int, TrainingTuple]:
    tree = KDTree(positions)
    ind_pos = tree.query_radius(positions, r=pos_dist)
    ind_nonneg = tree.query_radius(positions, r=neg_dist)
    tuples = {}
    for i in range(len(files)):
        positives = np.sort(ind_pos[i][ind_pos[i] != i])
        non_negatives = np.sort(ind_nonneg[i])
        tuples[i] = TrainingTuple(id=i, rel_scan_filepath=files[i], positives=positives,
                                  non_negatives=non_negatives, position=positions[i])
    return tuples


def training_tuples_path(cfg, branch, split):
    b = cfg.branch(branch)
    return os.path.join(SPLITS_DIR, f'{split}_{b["image"]}__{b["lidar"]}.pickle')


def get_training_tuples(cfg, branch, split='train', rebuild=False) -> Dict[int, TrainingTuple]:
    """split: 'train' (query.csv + database.csv) or 'val' (query_val.csv + database_val.csv)."""
    path = training_tuples_path(cfg, branch, split)
    if os.path.exists(path) and not rebuild:
        with open(path, 'rb') as f:
            return pickle.load(f)
    b = cfg.branch(branch)
    if split == 'train':
        sequences, csvs = cfg.sequences['train'], ['query', 'database']
    else:
        sequences, csvs = cfg.sequences['validation'], ['query_val', 'database_val']
    print(f'Building {split} tuples for branch {branch!r} ({b["image"]} / {b["lidar"]})')
    files, positions = _collect_elements(cfg.dataset_folder, sequences, csvs, b['image'], b['lidar'])
    tuples = build_tuples(files, positions, cfg.train['positive_distance'], cfg.train['negative_distance'])
    os.makedirs(SPLITS_DIR, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(tuples, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'  {len(tuples)} elements -> {path}')
    return tuples


# ------------------------------------------------------------------------------------------------
# Evaluation sets
# ------------------------------------------------------------------------------------------------

PROTOCOLS = ('evaluation', 'further_test')
ENVIRONMENTS = ('urban', 'highway')
DIRECTIONS = ('query2D_database3D', 'query3D_database2D')


def eval_set_names():
    """Experiment names in the order used in the paper tables."""
    return [(p, e, d) for p in PROTOCOLS for e in ENVIRONMENTS for d in DIRECTIONS]


def get_eval_set(cfg, branch, protocol, env, direction):
    """Returns (queries, database): lists of dicts {'file': relpath, 'x': float, 'y': float}.

    Queries come from query_val.csv and the database from database_val.csv. For 2D->3D the
    queries are camera images and the database LiDAR images; for 3D->2D it is the reverse.
    """
    b = cfg.branch(branch)
    root = cfg.dataset_folder
    q2d = direction == 'query2D_database3D'
    queries, database = [], []
    for seq in cfg.sequences['test'][protocol][env]:
        pos = load_positions(root, seq)
        for f in read_split(root, seq, 'query_val'):
            path = image_relpath(seq, b['image'], f) if q2d else lidar_relpath(seq, b['lidar'], f)
            queries.append({'file': path, 'x': pos[f][0], 'y': pos[f][1]})
        for f in read_split(root, seq, 'database_val'):
            path = lidar_relpath(seq, b['lidar'], f) if q2d else image_relpath(seq, b['image'], f)
            database.append({'file': path, 'x': pos[f][0], 'y': pos[f][1]})
    return queries, database

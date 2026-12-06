"""Evaluates CrossPlace on the KITTI-360 Test / Further Test sets (SaliencyI2PLoc protocol).

Evaluation follows the PointNetVLAD protocol (https://github.com/mikacuy/pointnetvlad): for every
query the database is ranked by Euclidean descriptor distance; a retrieval is correct if the
retrieved element lies within `d` metres of the query. Reported metrics: Recall@1, Recall@5,
Recall@1% and the mean metric error of the top-1 candidate. Both cross-modal directions are
evaluated: 2D-3D (camera queries vs. LiDAR database) and 3D-2D (LiDAR queries vs. camera database).

Examples
--------
# Full CrossPlace (late fusion by concatenation of the three branches), d = 10 m:
python eval/evaluate.py
# Table 11 of the paper (several thresholds; embeddings are computed only once):
python eval/evaluate.py --distances 1 2 5 10 20
# Table 10 of the paper (each branch alone + additive and concatenation fusion):
python eval/evaluate.py --ablation
# A single branch with a specific checkpoint:
python eval/evaluate.py --branches depth --weights depth=weights/depth/xxx_final.pth
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.neighbors import KDTree
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BRANCHES, REPO_ROOT, load_config  # noqa: E402
from datasets.base_datasets import load_image, make_transform  # noqa: E402
from datasets.kitti360 import eval_set_names, get_eval_set  # noqa: E402

SET_LABELS = {
    ('evaluation', 'urban'): 'Test Urban (00)', ('evaluation', 'highway'): 'Test Highway (03)',
    ('further_test', 'urban'): 'Further Urban (18)', ('further_test', 'highway'): 'Further Highway (07)',
}
DIR_LABELS = {'query2D_database3D': '2D-3D', 'query3D_database2D': '3D-2D'}


class _ImageList(Dataset):
    def __init__(self, root, files, channels, transform):
        self.root, self.files, self.channels, self.transform = root, files, channels, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return load_image(os.path.join(self.root, self.files[i]), self.channels, self.transform)


@torch.no_grad()
def compute_embeddings(model, root, files, channels, transform, device, batch_size=64, num_workers=8):
    model.eval()
    loader = DataLoader(_ImageList(root, files, channels, transform), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    out = [model(x.to(device)).cpu().numpy() for x in loader]
    return np.concatenate(out, axis=0)


def recall_metrics(db_emb, q_emb, db_pos, q_pos, distances, num_neighbors=25):
    """PointNetVLAD recall. Queries without any database element within `d` are not evaluated."""
    one_percent = max(int(round(len(db_emb) / 100.0)), 1)
    k = min(max(num_neighbors, one_percent), len(db_emb))
    _, nn_idx = KDTree(db_emb).query(q_emb, k=k)
    pos_tree = KDTree(db_pos)
    top1_error = np.linalg.norm(db_pos[nn_idx[:, 0]] - q_pos, axis=1)
    results = {}
    for d in distances:
        true_nbrs = pos_tree.query_radius(q_pos, r=d)
        recall = np.zeros(num_neighbors)
        one_pct_hits, errors, n_eval = 0, [], 0
        for i, gt in enumerate(true_nbrs):
            if len(gt) == 0:
                continue
            n_eval += 1
            errors.append(top1_error[i])
            hit = np.isin(nn_idx[i], gt)
            first = np.argmax(hit) if hit.any() else None
            if first is not None and first < num_neighbors:
                recall[first] += 1
            if hit[:one_percent].any():
                one_pct_hits += 1
        recall = np.cumsum(recall) / n_eval * 100
        results[d] = {'R@1': recall[0], 'R@5': recall[4], 'R@10': recall[9], 'R@1%': one_pct_hits / n_eval * 100,
                      'top1_error': float(np.mean(errors)), 'n_queries': n_eval, 'recall@N': recall.tolist()}
    return results


def evaluate(cfg, models, distances, configurations, device, batch_size=64, num_workers=8):
    """models: {branch: nn.Module}. configurations: {name: (list_of_branches, 'concat'|'add')}.
    Returns results[configuration][(protocol, env, direction)][distance] -> metrics."""
    transform = make_transform(cfg.model['image_size'])
    results = {name: {} for name in configurations}
    for key in eval_set_names():
        protocol, env, direction = key
        emb_q, emb_db = {}, {}
        for branch, model in models.items():
            queries, database = get_eval_set(cfg, branch, protocol, env, direction)
            ch = cfg.branch(branch)['channels']
            emb_q[branch] = compute_embeddings(model, cfg.dataset_folder, [e['file'] for e in queries], ch,
                                               transform, device, batch_size, num_workers)
            emb_db[branch] = compute_embeddings(model, cfg.dataset_folder, [e['file'] for e in database], ch,
                                                transform, device, batch_size, num_workers)
        q_pos = np.array([[e['x'], e['y']] for e in queries])
        db_pos = np.array([[e['x'], e['y']] for e in database])
        for name, (branches, fusion) in configurations.items():
            if fusion == 'add':
                q, db = sum(emb_q[b] for b in branches), sum(emb_db[b] for b in branches)
            else:
                q = np.concatenate([emb_q[b] for b in branches], axis=1)
                db = np.concatenate([emb_db[b] for b in branches], axis=1)
            results[name][key] = recall_metrics(db, q, db_pos, q_pos, distances)
        print(f'  done: {protocol} / {env} / {DIR_LABELS[direction]} ({len(queries)} queries, '
              f'{len(database)} database)', flush=True)
    return results


def format_table(results, distances, metric='R@1'):
    keys = eval_set_names()
    header = '| Configuration | d | ' + ' | '.join(
        f'{SET_LABELS[(p, e)]} {DIR_LABELS[dr]}' for p, e, dr in keys) + ' | Total |'
    lines = [f'**{metric}**', '', header, '|' + '---|' * (len(keys) + 3)]
    for name, res in results.items():
        for d in distances:
            vals = [res[k][d][metric] for k in keys]
            lines.append(f'| {name} | {d} m | ' + ' | '.join(f'{v:.2f}' for v in vals) + f' | {np.mean(vals):.2f} |')
    return '\n'.join(lines)


def to_jsonable(results):
    return {name: {'/'.join(k): {str(d): m for d, m in v.items()} for k, v in res.items()}
            for name, res in results.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None, help='YAML config (default: config/general_parameters.yaml)')
    ap.add_argument('--dataset-folder', default=None)
    ap.add_argument('--gpu', default=None, help="e.g. 'cuda:0' (default: cuda_device in the config)")
    ap.add_argument('--branches', nargs='+', default=list(BRANCHES), choices=BRANCHES)
    ap.add_argument('--weights', nargs='*', default=[], metavar='BRANCH=PATH',
                    help='override checkpoint paths, e.g. depth=weights/depth/x_final.pth')
    ap.add_argument('--distances', nargs='+', type=float, default=None, help='thresholds in metres')
    ap.add_argument('--fusion', choices=['concat', 'add'], default='concat')
    ap.add_argument('--ablation', action='store_true',
                    help='also report every branch alone and both fusion strategies (Table 10)')
    ap.add_argument('--metrics', nargs='+', default=['R@1', 'R@5', 'R@1%', 'top1_error'])
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--output', default=None, help='output prefix (default: results/<auto>)')
    args = ap.parse_args()

    cfg = load_config(args.config, args.dataset_folder, args.gpu)
    cfg.check_dataset()
    device = cfg.cuda_device if torch.cuda.is_available() else 'cpu'
    distances = args.distances or cfg.evaluate['distance_thresholds']
    distances = [int(d) if float(d).is_integer() else d for d in distances]
    weights = {b: cfg.weights_path(b) for b in args.branches}
    for w in args.weights:
        b, p = w.split('=', 1)
        weights[b] = p

    from model.crossplace import load_branch
    models = {}
    for b in args.branches:
        if not os.path.isfile(weights[b]):
            sys.exit(f'Checkpoint for branch {b!r} not found: {weights[b]}\n'
                     f'Download the released weights (README -> "Pretrained models") or train with train.py.')
        print(f'Loading {b} branch: {weights[b]}')
        models[b] = load_branch(cfg, b, weights[b], device)

    if len(args.branches) == 1:
        configurations = {args.branches[0]: (args.branches, 'concat')}
    else:
        name = 'CrossPlace (' + '+'.join(args.branches) + f', {args.fusion})'
        configurations = {name: (args.branches, args.fusion)}
        if args.ablation:
            configurations = {**{b: ([b], 'concat') for b in args.branches},
                              'Late fusion (add)': (args.branches, 'add'),
                              'Late fusion (concat)': (args.branches, 'concat')}

    results = evaluate(cfg, models, distances, configurations, device, args.batch_size, args.num_workers)

    report = '\n\n'.join(format_table(results, distances, m) for m in args.metrics)
    print('\n' + report)
    prefix = args.output or os.path.join(REPO_ROOT, 'results', '_'.join(args.branches) +
                                         ('_ablation' if args.ablation else f'_{args.fusion}'))
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    with open(prefix + '.md', 'w') as f:
        f.write(report + '\n')
    with open(prefix + '.json', 'w') as f:
        json.dump({'weights': weights, 'distances': distances, 'results': to_jsonable(results)}, f, indent=1)
    print(f'\nSaved {prefix}.md / .json')


if __name__ == '__main__':
    main()

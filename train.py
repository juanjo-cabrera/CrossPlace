"""Trains one CrossPlace branch (depth, semantic or intensity).

The three branches are trained independently with the same recipe (paper, Sec. 4.4 / Table 5)
and fused afterwards by concatenating their descriptors (eval/evaluate.py).

Examples:
    python train.py --branch depth --gpu cuda:0
    python train.py --branch semantic --gpu cuda:1
    python train.py --branch intensity
    python train.py --branch depth --debug      # 2 batches per phase, smoke test
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from config import BRANCHES, REPO_ROOT, load_config
from datasets.dataset_utils import make_dataloaders
from losses.truncated_smoothap import TruncatedSmoothAP
from model.crossplace import build_branch
from training.trainer import multistaged_training_step, print_stats


def set_seed(seed):
    random.seed(seed)  # the batch sampler uses the `random` module
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mean_stats(running):
    out = {}
    for key in running[0]:
        vals = [r[key] for r in running]
        out[key] = {k: np.mean([v[k] for v in vals]) for k in vals[0]} if isinstance(vals[0], dict) else np.mean(vals)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--branch', required=True, choices=BRANCHES)
    ap.add_argument('--config', default=None)
    ap.add_argument('--dataset-folder', default=None)
    ap.add_argument('--gpu', default=None, help="e.g. 'cuda:1' (default: cuda_device in the config)")
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None, help='random seed (default: train.seed in the config)')
    ap.add_argument('--debug', action='store_true', help='run only 2 batches per phase')
    ap.add_argument('--wandb', action='store_true', help='log to Weights & Biases (project CrossPlace)')
    ap.add_argument('--no-eval', action='store_true', help='skip the final evaluation on the test sets')
    args = ap.parse_args()

    cfg = load_config(args.config, args.dataset_folder, args.gpu)
    cfg.check_dataset()
    t = cfg.train
    epochs = args.epochs or t['epochs']
    seed = t['seed'] if args.seed is None else args.seed
    set_seed(seed)

    device = cfg.cuda_device if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda'):
        torch.cuda.set_device(device)

    model = build_branch(cfg, args.branch, pretrained=True).to(device)
    print(f'Branch {args.branch!r}: {cfg.branch(args.branch)}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M '
          f'({sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M trainable)')

    loaders = make_dataloaders(cfg, args.branch, validation=True)
    loss_fn = TruncatedSmoothAP(tau1=t['tau1'], similarity=t['similarity'],
                                positives_per_query=t['positives_per_query'])
    optimizer = torch.optim.Adam(model.parameters(), lr=t['initial_lr'], weight_decay=t['weight_decay'])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, t['scheduler_milestones'], gamma=0.1)

    run_name = f'crossplace_{args.branch}_{time.strftime("%Y%m%d_%H%M")}' + ('' if args.seed is None else f'_seed{seed}')
    out_dir = os.path.join(REPO_ROOT, 'weights', args.branch)
    os.makedirs(out_dir, exist_ok=True)
    best_path, final_path = (os.path.join(out_dir, f'{run_name}_{s}.pth') for s in ('best', 'final'))

    if args.wandb:
        import wandb
        wandb.init(project='CrossPlace', name=run_name,
                   config={'branch': args.branch, **cfg.branch(args.branch), **cfg.model, **t})

    history, best_recall, t0 = [], -1.0, time.time()
    for epoch in range(1, epochs + 1):
        metrics = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr']}
        for phase in ['train', 'val']:
            running = []
            for n, (batch, pos_mask, neg_mask) in enumerate(loaders[phase]):
                if args.debug and n >= 2:
                    break
                running.append(multistaged_training_step(batch, pos_mask, neg_mask, model, phase, device,
                                                         optimizer, loss_fn))
                if phase == 'train' and (n + 1) % 10 == 0:
                    print(f'  [epoch {epoch}] batch {n + 1}: loss {running[-1]["loss"]:.4f} '
                          f'({(time.time() - t0) / 60:.1f} min)', flush=True)
            stats = mean_stats(running)
            print(f'[epoch {epoch}/{epochs}] ', end='')
            print_stats(phase, stats)
            metrics[phase] = {'loss': stats['loss'], 'recall@1': stats['recall'][1], 'AP': stats['ap']}

        if metrics['val']['recall@1'] > best_recall:
            best_recall = metrics['val']['recall@1']
            torch.save(model.state_dict(), best_path)
            metrics['saved_best'] = True
            print(f'Saved best checkpoint (val Recall@1 {best_recall:.4f}): {best_path}')
        history.append(metrics)
        if args.wandb:
            wandb.log(metrics)
        scheduler.step()

    torch.save(model.state_dict(), final_path)
    print(f'Saved final checkpoint: {final_path}')
    with open(os.path.join(out_dir, f'{run_name}_history.json'), 'w') as f:
        json.dump(history, f, indent=1)

    if not args.no_eval and not args.debug:
        from eval.evaluate import evaluate, format_table
        model.eval()
        d = cfg.evaluate['distance_thresholds']
        results = evaluate(cfg, {args.branch: model}, d, {args.branch: ([args.branch], 'concat')}, device)
        report = '\n\n'.join(format_table(results, d, m) for m in ['R@1', 'R@5', 'R@1%'])
        print('\nFinal checkpoint on the test sets:\n' + report)
        with open(os.path.join(out_dir, f'{run_name}_final_eval.md'), 'w') as f:
            f.write(report + '\n')


if __name__ == '__main__':
    main()

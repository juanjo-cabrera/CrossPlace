# Adapted from MinkLoc3Dv2: https://github.com/jac99/MinkLoc3Dv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.base_datasets import TrainingDataset, make_transform
from datasets.kitti360 import get_training_tuples
from datasets.samplers import BatchSampler


def make_collate_fn(dataset: TrainingDataset, batch_split_size=None):
    """Stacks a batch and computes its positives / negatives masks.

    positives_mask[i, j]: element j lies within the positive distance of element i (j != i)
    negatives_mask[i, j]: element j lies beyond the negative distance of element i
    If batch_split_size is set, images are returned as a list of chunks of that size.
    """
    def collate_fn(data_list):
        imgs = [e[0] for e in data_list]
        labels = np.array([e[1] for e in data_list])
        positives_mask = np.stack([np.isin(labels, dataset.queries[l].positives) for l in labels])
        negatives_mask = np.stack([~np.isin(labels, dataset.queries[l].non_negatives) for l in labels])
        positives_mask = torch.from_numpy(positives_mask)
        negatives_mask = torch.from_numpy(negatives_mask)

        if batch_split_size is None or batch_split_size == 0:
            batch = torch.stack(imgs)
        else:
            batch = [torch.stack(imgs[i:i + batch_split_size]) for i in range(0, len(imgs), batch_split_size)]
        return batch, positives_mask, negatives_mask

    return collate_fn


def make_dataloaders(cfg, branch, validation=True):
    channels = cfg.branch(branch)['channels']
    transform = make_transform(cfg.model['image_size'])
    t = cfg.train

    datasets = {'train': TrainingDataset(cfg.dataset_folder, get_training_tuples(cfg, branch, 'train'),
                                         channels, transform)}
    if validation:
        datasets['val'] = TrainingDataset(cfg.dataset_folder, get_training_tuples(cfg, branch, 'val'),
                                          channels, transform)

    loaders = {}
    sampler = BatchSampler(datasets['train'], batch_size=t['batch_size'])
    loaders['train'] = DataLoader(datasets['train'], batch_sampler=sampler,
                                  collate_fn=make_collate_fn(datasets['train'], t['batch_split_size']),
                                  num_workers=t['num_workers'], pin_memory=True)
    if validation:
        sampler = BatchSampler(datasets['val'], batch_size=t['val_batch_size'])
        loaders['val'] = DataLoader(datasets['val'], batch_sampler=sampler,
                                    collate_fn=make_collate_fn(datasets['val'], t['batch_split_size']),
                                    num_workers=t['num_workers'], pin_memory=True)
    return loaders

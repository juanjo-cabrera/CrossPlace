# Code taken from MinkLoc3Dv2 repo: https://github.com/jac99/MinkLoc3Dv2.git

import numpy as np
from typing import List
import torch
from torch.utils.data import DataLoader
import MinkowskiEngine as ME
from sklearn.neighbors import KDTree
import sys
import os
# Get the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory by going one level up
parent_dir = os.path.dirname(current_dir)
# Add the parent directory to sys.path
sys.path.append(parent_dir)
from config import PARAMS 
from datasets.quantization import quantizer
from datasets.base_datasets import EvaluationTuple, TrainingDataset
import torchvision.transforms as transforms
from datasets.samplers import BatchSampler




def make_datasets(validation: bool = True):
    # Create training and validation datasets
    datasets = {}

    # PoinNetVLAD datasets (RobotCar and Inhouse)
    # PNV datasets have their own transform
    datasets['train'] = TrainingDataset(PARAMS.dataset_folder, PARAMS.train_file,
                                           transform=transforms.Compose([transforms.Resize((64, 1024)),
                                                                      transforms.ToTensor()]))
    if validation:
        datasets['val'] = TrainingDataset(PARAMS.dataset_folder, PARAMS.val_file, transform=transforms.Compose([transforms.Resize((64, 1024)),
                                                                      transforms.ToTensor()]))

    return datasets


def make_collate_fn(dataset: TrainingDataset, batch_split_size=None):
    # quantizer: converts to polar (when polar coords are used) and quantizes
    # batch_split_size: if not None, splits the batch into a list of multiple mini-batches with batch_split_size elems
    def collate_fn(data_list):
        # Constructs a batch object
        imgs = [e[0] for e in data_list]
        labels = [e[1] for e in data_list]


        # Compute positives and negatives mask
        positives_mask = [[in_sorted_array(e, dataset.queries[label].positives) for e in labels] for label in labels]
        negatives_mask = [[not in_sorted_array(e, dataset.queries[label].non_negatives) for e in labels] for label in labels]
        positives_mask = torch.tensor(positives_mask)
        negatives_mask = torch.tensor(negatives_mask)

   
        if batch_split_size is None or batch_split_size == 0:
            batch = imgs

        else:
            # Split the batch into chunks
            batch = []
            for i in range(0, len(imgs), batch_split_size):
                minibatch = imgs[i:i + batch_split_size]      
                batch.append(minibatch)

        return batch, positives_mask, negatives_mask

    return collate_fn



def make_dataloaders(validation=True):
    """
    Create training and validation dataloaders that return groups of k=2 similar elements
    :param train_params:
    :param model_params:
    :return:
    """
    datasets = make_datasets(validation=validation)
    dataloders = {}
    train_sampler = BatchSampler(datasets['train'], batch_size=PARAMS.batch_size,
                                 batch_size_limit=PARAMS.batch_size_limit,
                                 batch_expansion_rate=PARAMS.batch_expansion_rate)

    # Collate function collates items into a batch and applies a 'set transform' on the entire batch
    train_collate_fn = make_collate_fn(datasets['train'], PARAMS.batch_split_size)
    dataloders['train'] = DataLoader(datasets['train'], batch_sampler=train_sampler,
                                     collate_fn=train_collate_fn, num_workers=PARAMS.num_workers,
                                     pin_memory=True)
    if validation and 'val' in datasets:
        val_collate_fn = make_collate_fn(datasets['val'], PARAMS.batch_split_size)
        val_sampler = BatchSampler(datasets['val'], batch_size=PARAMS.val_batch_size)
        # Collate function collates items into a batch and applies a 'set transform' on the entire batch
        # Currently validation dataset has empty set_transform function, but it may change in the future
        dataloders['val'] = DataLoader(datasets['val'], batch_sampler=val_sampler, collate_fn=val_collate_fn,
                                       num_workers=PARAMS.num_workers, pin_memory=True)

    return dataloders


def filter_query_elements(query_set: List[EvaluationTuple], map_set: List[EvaluationTuple],
                          dist_threshold: float) -> List[EvaluationTuple]:
    # Function used in evaluation dataset generation
    # Filters out query elements without a corresponding map element within dist_threshold threshold
    map_pos = np.zeros((len(map_set), 2), dtype=np.float32)
    for ndx, e in enumerate(map_set):
        map_pos[ndx] = e.position

    # Build a kdtree
    kdtree = KDTree(map_pos)

    filtered_query_set = []
    count_ignored = 0
    for ndx, e in enumerate(query_set):
        position = e.position.reshape(1, -1)
        nn = kdtree.query_radius(position, dist_threshold, count_only=True)[0]
        if nn > 0:
            filtered_query_set.append(e)
        else:
            count_ignored += 1

    print(f"{count_ignored} query elements ignored - not having corresponding map element within {dist_threshold} [m] "
          f"radius")
    return filtered_query_set


def in_sorted_array(e: int, array: np.ndarray) -> bool:
    pos = np.searchsorted(array, e)
    if pos == len(array) or pos == -1:
        return False
    else:
        return array[pos] == e


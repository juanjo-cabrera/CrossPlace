import os
from typing import Dict

import numpy as np
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset


class TrainingTuple:
    """A training/validation element.

    id: consecutive element id, rel_scan_filepath: image path relative to the dataset root,
    positives: sorted ids within the positive distance (excluding itself),
    non_negatives: sorted ids within the negative distance, position: (x, y) in metres.
    """

    def __init__(self, id: int, rel_scan_filepath: str, positives: np.ndarray,
                 non_negatives: np.ndarray, position: np.ndarray):
        assert position.shape == (2,)
        self.id = id
        self.rel_scan_filepath = rel_scan_filepath
        self.positives = positives
        self.non_negatives = non_negatives
        self.position = position


def make_transform(image_size=(64, 1024)):
    return transforms.Compose([transforms.Resize(tuple(image_size)), transforms.ToTensor()])


def load_image(path, channels, transform):
    """Reads a panoramic projection as a (channels, H, W) float tensor in [0, 1].

    channels=1 -> grayscale (RGB inputs such as the camera intensity image are converted with
    the ITU-R 601-2 luma transform), channels=3 -> RGB (semantic colour maps).
    """
    img = Image.open(path).convert('RGB' if channels == 3 else 'L')
    return transform(img)


class TrainingDataset(Dataset):
    def __init__(self, dataset_path: str, tuples: Dict[int, TrainingTuple], channels: int, transform):
        assert os.path.isdir(dataset_path), f'Cannot access dataset path: {dataset_path}'
        self.dataset_path = dataset_path
        self.queries = tuples
        self.channels = channels
        self.transform = transform
        print(f'{len(self)} elements in the dataset')

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, ndx):
        path = os.path.join(self.dataset_path, self.queries[ndx].rel_scan_filepath)
        return load_image(path, self.channels, self.transform), ndx

    def get_positives(self, ndx):
        return self.queries[ndx].positives

    def get_non_negatives(self, ndx):
        return self.queries[ndx].non_negatives

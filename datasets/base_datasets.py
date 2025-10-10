# Base dataset classes, inherited by dataset-specific classes
import os
import pickle
from typing import List
from typing import Dict
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import sys
# Get the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory by going one level up
parent_dir = os.path.dirname(current_dir)
# Add the parent directory to sys.path
sys.path.append(parent_dir)
from config import PARAMS 
import time


class TrainingTuple:
    # Tuple describing an element for training/validation
    def __init__(self, id: int, rel_scan_filepath: str, positives: np.ndarray,
                 non_negatives: np.ndarray, position: np.ndarray):
        # id: element id (ids start from 0 and are consecutive numbers)
        # ts: timestamp
        # rel_scan_filepath: relative path to the scan
        # positives: sorted ndarray of positive elements id
        # negatives: sorted ndarray of elements id
        # position: x, y position in meters (northing, easting)
        assert position.shape == (2,)

        self.id = id
        self.rel_scan_filepath = rel_scan_filepath
        self.positives = positives
        self.non_negatives = non_negatives
        self.position = position


class EvaluationTuple:
    # Tuple describing an evaluation set element
    def __init__(self, rel_scan_filepath: str, position: np.array):
        # position: x, y position in meters
        assert position.shape == (2,)
        self.rel_scan_filepath = rel_scan_filepath
        self.position = position

    def to_tuple(self):
        return self.timestamp, self.rel_scan_filepath, self.position


class TrainingDataset(Dataset):
    def __init__(self, dataset_path, query_filename, transform=None, set_transform=None):
        # remove_zero_points: remove points with all zero coords
        assert os.path.exists(dataset_path), 'Cannot access dataset path: {}'.format(dataset_path)
        self.dataset_path = dataset_path
        self.query_filepath = os.path.join(dataset_path, query_filename)
        assert os.path.exists(self.query_filepath), 'Cannot access query file: {}'.format(self.query_filepath)
        self.transform = transform
        self.set_transform = set_transform
        self.queries: Dict[int, TrainingTuple] = pickle.load(open(self.query_filepath, 'rb'))
        print('{} queries in the dataset'.format(len(self)))


    def __len__(self):
        return len(self.queries)

    def __getitem__(self, ndx):
        # Load point cloud and apply transform
        # start_time = time.time()
        file_pathname = os.path.join(self.dataset_path, self.queries[ndx].rel_scan_filepath)
        img = Image.open(file_pathname)
        img = process_image(img, transform=self.transform)
        if PARAMS.use_depth_intensity:
            intensity_pathname = file_pathname.replace(PARAMS.input_lidar, PARAMS.intensity_lidar)
            if intensity_pathname == file_pathname:
                intensity_pathname = file_pathname.replace(PARAMS.input_image, PARAMS.intensity_image)
            intensity_img = Image.open(intensity_pathname)
            intensity_img = process_image(intensity_img, transform=self.transform)
            # Combine the two torch images
            img = torch.cat((img, intensity_img), dim=0)  # Concatenate along the channel dimension
        elif PARAMS.use_semantic_depth:
            # Load semantic depth image
            semantic_pathname = file_pathname.replace(PARAMS.input_lidar, PARAMS.sem_lidar)
            if semantic_pathname == file_pathname:
                semantic_pathname = file_pathname.replace(PARAMS.input_image, PARAMS.sem_image)
            semantic_img = Image.open(semantic_pathname)
            semantic_img = process_image(semantic_img, transform=self.transform)
            # Combine the two torch images
            img = torch.cat((semantic_img, img), dim=0)
        elif PARAMS.use_semantic_intensity:            
            # Load semantic intensity image
            intensity_pathname = file_pathname.replace(PARAMS.input_lidar, PARAMS.intensity_lidar)
            if intensity_pathname == file_pathname:
                intensity_pathname = file_pathname.replace(PARAMS.input_image, PARAMS.intensity_image)
            intensity_img = Image.open(intensity_pathname)
            intensity_img = process_image(intensity_img, transform=self.transform)

            file_pathname = os.path.join(self.dataset_path, self.queries[ndx].rel_scan_filepath)
            semantic_pathname = file_pathname.replace(PARAMS.input_lidar, PARAMS.sem_lidar)
            if semantic_pathname == file_pathname:
                semantic_pathname = file_pathname.replace(PARAMS.input_image, PARAMS.sem_image)
            semantic_img = Image.open(semantic_pathname)
            semantic_img = process_image(semantic_img, transform=self.transform)
            # Combine the two torch images
            img = torch.cat((semantic_img, intensity_img), dim=0)
        elif PARAMS.use_semantic_depth_intensity:
            # Load semantic depth image
            semantic_pathname = file_pathname.replace(PARAMS.input_lidar, PARAMS.sem_lidar)
            if semantic_pathname == file_pathname:
                semantic_pathname = file_pathname.replace(PARAMS.input_image, PARAMS.sem_image)
            semantic_img = Image.open(semantic_pathname)
            semantic_img = process_image(semantic_img, transform=self.transform)

            # Load intensity image
            file_pathname = os.path.join(self.dataset_path, self.queries[ndx].rel_scan_filepath)
            intensity_pathname = file_pathname.replace(PARAMS.input_lidar, PARAMS.intensity_lidar)
            if intensity_pathname == file_pathname:
                intensity_pathname = file_pathname.replace(PARAMS.input_image, PARAMS.intensity_image)
            intensity_img = Image.open(intensity_pathname)
            intensity_img = process_image(intensity_img, transform=self.transform)

            # Combine the two torch images
            img = torch.cat((semantic_img, img, intensity_img), dim=0)
            
        
        # end_time = time.time()
        # print(f"Loading image {ndx} took {end_time - start_time:.4f} seconds")
        return img, ndx

    def get_positives(self, ndx):
        return self.queries[ndx].positives

    def get_non_negatives(self, ndx):
        return self.queries[ndx].non_negatives
    

def process_image(img, transform=None):
    # if image has 3 channels, convert to grayscale
    if img.mode == 'RGB' and not 'semantic' in img.filename:
        img = img.convert('L')
    if PARAMS.input_image == 'equirectangular_dav2' or PARAMS.input_image == 'equirectangular_dav2_cropped':
        # invert the image range, as the input is in the range [0, 255]
        img = Image.eval(img, lambda x: 255 - x)
        # show the PIL image
        # img.show()
    # else:
    #     if PARAMS.use_3_channels and not 'semantic' in PARAMS.input_image:
    #         # convert to 3 channels by repeating the grayscale channel
    #         img = img.convert('RGB')

    if PARAMS.input_image == 'velodyne_spherical' or PARAMS.input_image == 'velodyne_remission':
        print('Flipping image horizontally...')
        # flip the image horizontally
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    if transform is not None:
            img = transform(img)
    return img


class EvaluationSet:
    # Evaluation set consisting of map and query elements
    def __init__(self, query_set: List[EvaluationTuple] = None, map_set: List[EvaluationTuple] = None):
        self.query_set = query_set
        self.map_set = map_set

    def save(self, pickle_filepath: str):
        # Pickle the evaluation set

        # Convert data to tuples and save as tuples
        query_l = []
        for e in self.query_set:
            query_l.append(e.to_tuple())

        map_l = []
        for e in self.map_set:
            map_l.append(e.to_tuple())
        pickle.dump([query_l, map_l], open(pickle_filepath, 'wb'))

    def load(self, pickle_filepath: str):
        # Load evaluation set from the pickle
        query_l, map_l = pickle.load(open(pickle_filepath, 'rb'))

        self.query_set = []
        for e in query_l:
            self.query_set.append(EvaluationTuple(e[0], e[1], e[2]))

        self.map_set = []
        for e in map_l:
            self.map_set.append(EvaluationTuple(e[0], e[1], e[2]))

    def get_map_positions(self):
        # Get map positions as (N, 2) array
        positions = np.zeros((len(self.map_set), 2), dtype=self.map_set[0].position.dtype)
        for ndx, pos in enumerate(self.map_set):
            positions[ndx] = pos.position
        return positions

    def get_query_positions(self):
        # Get query positions as (N, 2) array
        positions = np.zeros((len(self.query_set), 2), dtype=self.query_set[0].position.dtype)
        for ndx, pos in enumerate(self.query_set):
            positions[ndx] = pos.position
        return positions


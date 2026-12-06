import numpy as np
UNIFIED_LABELS = [
    # id, name, color (RGB)
    (0,  "road",          (128, 64, 128)),
    (1,  "sidewalk",      (244, 35, 232)),
    (2,  "building",      (70, 70, 70)),
    (3,  "wall/fence",    (190, 153, 153)),
    (4,  "pole",          (153, 153, 153)),
    (5,  "traffic light", (250, 170, 30)),
    (6,  "traffic sign",  (220, 220, 0)),
    (7,  "vegetation",    (107, 142, 35)),
    (8,  "terrain",       (152, 251, 152)),
    (9,  "person",        (220, 20, 60)),
    (10, "rider",         (255, 0, 0)),
    (11, "car",           (0, 0, 142)),
    (12, "truck",         (0, 0, 70)),
    (13, "bus",           (0, 60, 100)),
    (14, "motorcycle",    (0, 0, 230)),
    (15, "bicycle",       (119, 11, 32)),
    (16, "unknown",       (0, 0, 0)),
]

# Mapeo de trainId Cityscapes a unified
CITYSCAPES_TO_UNIFIED = {
    0: 0,   # road
    1: 1,   # sidewalk
    2: 2,   # building
    3: 3,   # wall
    4: 3,   # fence
    5: 4,   # pole
    6: 5,   # traffic light
    7: 6,   # traffic sign
    8: 7,   # vegetation
    9: 8,   # terrain
    10: 16, # sky (no lidar)
    11: 9,  # person
    12: 10, # rider
    13: 11, # car
    14: 12, # truck
    15: 13, # bus
    16: 16, # train (opcional: 13)
    17: 14, # motorcycle
    18: 15, # bicycle
    255: 16 # void
}

# Mapeo de trainId KITTI-360 a unified
KITTI360_TO_UNIFIED = {
    0: 0,   # road
    1: 1,   # sidewalk
    2: 2,   # building
    3: 3,   # wall
    4: 3,   # fence
    5: 4,   # pole
    6: 5,   # traffic light
    7: 6,   # traffic sign
    8: 7,   # vegetation
    9: 8,   # terrain
    10: 16, # sky (no lidar)
    11: 9,  # person
    12: 10, # rider
    13: 11, # car
    14: 12, # truck
    15: 13, # bus
    16: 16, # train (opcional: 13)
    17: 14, # motorcycle
    18: 15, # bicycle
    255: 16 # void
}


MINKUNET_TO_UNIFIED = {
    0: 16,   # unlabeled -> unknown
    1: 11,   # car
    2: 15,   # bicycle
    3: 14,   # motorcycle
    4: 12,   # truck
    5: 16,   # other-vehicle -> unknown
    6: 9,    # person
    7: 10,   # bicyclist -> rider
    8: 10,   # motorcyclist -> rider
    9: 0,    # road
    10: 16,  # parking -> unknown
    11: 1,   # sidewalk
    12: 8,   # other-ground -> terrain
    13: 2,   # building
    14: 3,   # fence -> wall/fence
    15: 7,   # vegetation
    16: 7,   # trunk -> vegetation
    17: 8,   # terrain
    18: 4,   # pole
    19: 6,   # traffic-sign
}

def map_to_unified(label_map, dataset='cityscapes'):
    """
    Map a label map (trainId) from cityscapes or kitti360 to the unified label set.
    """
    if dataset == 'cityscapes':
        mapping = CITYSCAPES_TO_UNIFIED
    elif dataset == 'kitti360':
        mapping = KITTI360_TO_UNIFIED
    else:
        raise ValueError("dataset must be 'cityscapes' or 'kitti360'")
    unified_map = np.full_like(label_map, 16)  # default to unknown
    for src_id, unified_id in mapping.items():
        unified_map[label_map == src_id] = unified_id
    return unified_map

def get_unified_palette():
    return [color for _, _, color in UNIFIED_LABELS]

def map_minkunet_to_unified(minkunet_pred):
    """
    Map a MinkUNet prediction (0-19) to the unified label set.
    Args:
        minkunet_pred: np.ndarray con valores 0-19 (output de MinkUNet)
    Returns:
        unified_map: np.ndarray con valores unified (0-16)
    """
    mapping = np.vectorize(MINKUNET_TO_UNIFIED.get)
    return mapping(minkunet_pred)
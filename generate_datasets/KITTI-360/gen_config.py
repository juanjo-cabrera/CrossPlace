"""Loads generation.yaml (override the file with the CROSSPLACE_GEN_CONFIG environment variable)."""
import os
import yaml

_here = os.path.dirname(os.path.abspath(__file__))


class _GenConfig:
    def __init__(self, path):
        with open(path) as f:
            cfg = yaml.safe_load(f)
        self.dataset_folder = cfg['dataset_folder']
        self.cuda_device = cfg.get('cuda_device', 'cuda:0')
        self.lama_path = cfg.get('lama_path')
        self.depth_anything_v2_path = cfg.get('depth_anything_v2_path')
        self.minkunet_path = cfg.get('minkunet_path')
        self.minkunet_weights_path = cfg.get('minkunet_weights_path')


PARAMS = _GenConfig(os.environ.get('CROSSPLACE_GEN_CONFIG', os.path.join(_here, 'generation.yaml')))

import os
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, 'config', 'general_parameters.yaml')
BRANCHES = ('depth', 'semantic', 'intensity')


class Config:
    """Thin attribute wrapper around config/general_parameters.yaml."""

    def __init__(self, path=None):
        path = path or os.environ.get('CROSSPLACE_CONFIG', DEFAULT_CONFIG)
        with open(path) as f:
            cfg = yaml.safe_load(f)
        self.path = path
        self.dataset_folder = cfg['dataset_folder']
        self.cuda_device = cfg.get('cuda_device', 'cuda:0')
        self.sequences = cfg['sequences']
        self.branches = cfg['branches']
        self.model = cfg['model']
        self.train = cfg['train']
        self.evaluate = cfg['evaluate']

    def branch(self, name):
        if name not in self.branches:
            raise ValueError(f'Unknown branch {name!r}; expected one of {list(self.branches)}')
        return self.branches[name]

    def weights_path(self, branch):
        p = self.evaluate['weights'][branch]
        return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)

    def check_dataset(self):
        if not os.path.isdir(self.dataset_folder):
            raise FileNotFoundError(
                f'dataset_folder {self.dataset_folder!r} does not exist. Set it in {self.path} '
                f'or pass --dataset-folder (see README -> "Data").')


def load_config(path=None, dataset_folder=None, cuda_device=None):
    cfg = Config(path)
    if dataset_folder is not None:
        cfg.dataset_folder = dataset_folder
    if cuda_device is not None:
        cfg.cuda_device = cuda_device
    return cfg

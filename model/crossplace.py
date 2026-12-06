"""CrossPlace model: one CosPlace branch per bridging source, fused by concatenation.

The CosPlace network definition (GeoLocalizationNet: torchvision ResNet without avgpool/fc,
followed by L2Norm -> GeM -> Linear -> L2Norm) is reproduced here from
https://github.com/gmberton/CosPlace (MIT License, (c) 2022 G. Berton, C. Masone, B. Caputo)
so that evaluating released CrossPlace checkpoints needs neither internet access nor the
upstream repository. Training initialises the branches from the official CosPlace SF-XL weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

COSPLACE_URL = 'https://github.com/gmberton/CosPlace/releases/download/v1.0/{backbone}_{dim}_cosplace.pth'
FEATURES_DIM = {'ResNet18': 512, 'ResNet50': 2048, 'ResNet101': 2048, 'ResNet152': 2048}


class L2Norm(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, p=2.0, dim=self.dim)


class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)


class Flatten(nn.Module):
    def forward(self, x):
        assert x.shape[2] == x.shape[3] == 1, f'{x.shape[2]} != {x.shape[3]} != 1'
        return x[:, :, 0, 0]


class GeoLocalizationNet(nn.Module):
    """CosPlace network (same module layout/state-dict keys as the upstream implementation)."""

    def __init__(self, backbone='ResNet152', fc_output_dim=1024):
        super().__init__()
        if backbone not in FEATURES_DIM:
            raise ValueError(f'backbone must be one of {list(FEATURES_DIM)}')
        resnet = getattr(torchvision.models, backbone.lower())(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # drop avgpool + fc
        self.aggregation = nn.Sequential(L2Norm(), GeM(), Flatten(),
                                         nn.Linear(FEATURES_DIM[backbone], fc_output_dim), L2Norm())

    def forward(self, x):
        return self.aggregation(self.backbone(x))


class CrossPlaceBranch(nn.Module):
    """A single CrossPlace branch (depth, semantic or intensity).

    The same weights embed both the camera-derived and the LiDAR-derived image of a bridging
    source, which is what places both sensors in a unified descriptor space.

    Args:
        in_channels: 1 for depth/intensity (grayscale), 3 for semantic colour maps.
        pretrained: initialise from the CosPlace SF-XL checkpoint (needed for training only).
    """

    def __init__(self, in_channels=1, backbone='ResNet152', output_dim=1024, pretrained=False):
        super().__init__()
        self.model = GeoLocalizationNet(backbone, output_dim)
        if pretrained:
            state = torch.hub.load_state_dict_from_url(COSPLACE_URL.format(backbone=backbone, dim=output_dim),
                                                       map_location='cpu')
            self.model.load_state_dict(state)
            # As in CosPlace, layers before layer3 (conv1, bn1, layer1, layer2) are frozen.
            for name, child in zip(['conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2'],
                                   list(self.model.backbone.children())[:6]):
                for p in child.parameters():
                    p.requires_grad = False

        if in_channels != 3:
            # Replace the RGB stem by an `in_channels` one initialised with the mean RGB filter.
            # The new conv1 is trainable (it is not covered by the freezing above).
            conv1 = self.model.backbone[0]
            new_conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                new_conv1.weight[:] = conv1.weight.mean(dim=1, keepdim=True)
            self.model.backbone[0] = new_conv1

    def forward(self, x):
        return self.model(x)


class CrossPlace(nn.Module):
    """Late fusion of the three branches: the global descriptor is the concatenation of the
    (individually L2-normalised) depth, semantic and intensity descriptors."""

    def __init__(self, branches: dict):
        super().__init__()
        self.branches = nn.ModuleDict(branches)

    def forward(self, inputs: dict):
        return torch.cat([self.branches[name](inputs[name]) for name in self.branches], dim=1)


def build_branch(cfg, branch, pretrained=False):
    return CrossPlaceBranch(in_channels=cfg.branch(branch)['channels'], backbone=cfg.model['backbone'],
                            output_dim=cfg.model['output_dim'], pretrained=pretrained)


def load_branch(cfg, branch, weights_path, device='cpu'):
    model = build_branch(cfg, branch, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    return model.to(device).eval()

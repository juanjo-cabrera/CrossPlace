import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
# Get the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory by going one level up
parent_dir = os.path.dirname(current_dir)
# Add the parent directory to sys.path
sys.path.append(parent_dir)
from config.config import PARAMS

class DepthCosplace(nn.Module):
    def __init__(self, input_channels=1, backbone='ResNet101', output_dim=512):
        super().__init__()
        cosplace = torch.hub.load("gmberton/cosplace", "get_trained_model", backbone=backbone, fc_output_dim=output_dim)
        
        if not PARAMS.use_3_channels:
            conv1 = cosplace.backbone[0]
            if backbone == 'VGG16':
                new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            else:
                new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=[7, 7], stride=[2, 2], padding=[3, 3], bias=False)
            with torch.no_grad():
                new_conv1.weight[:, :, :, :]  = conv1.weight.mean(dim=1, keepdim=True)
            cosplace.backbone[0] = new_conv1
        self.model = cosplace
    def forward(self, input):
        out = self.model(input)
        return out
    
class SemanticDepthCosplace(nn.Module):
    def __init__(self, input_channels=4, backbone='ResNet101', output_dim=512):
        super().__init__()
        cosplace = torch.hub.load("gmberton/cosplace", "get_trained_model", backbone=backbone, fc_output_dim=output_dim)
        
        # Replace the first convolutional layer to accept 4 channels (3 semantic + 1 depth)
        conv1 = cosplace.backbone[0]
        if backbone == 'VGG16':
            new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        else:
            new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=[7, 7], stride=[2, 2], padding=[3, 3], bias=False)
        
        # Initialize the weights for the 4 channels
        with torch.no_grad():
            # Copy the original weights for the first 3 channels (semantic)
            new_conv1.weight[:, :3, :, :] = conv1.weight[:, :3, :, :]
            # Initialize the 4th channel (depth) with the mean of the original weights
            new_conv1.weight[:, 3:, :, :] = conv1.weight.mean(dim=1, keepdim=True)
        
        cosplace.backbone[0] = new_conv1
        self.model = cosplace
        
    def forward(self, input):
        out = self.model(input)
        return out
    
class DepthIntensityCosplace(nn.Module):
    def __init__(self, input_channels=2, backbone='ResNet101', output_dim=512):
        super().__init__()
        cosplace = torch.hub.load("gmberton/cosplace", "get_trained_model", backbone=backbone, fc_output_dim=output_dim)
        
        # Replace the first convolutional layer to accept 2 channels (1 depth + 1 intensity)
        conv1 = cosplace.backbone[0]
        if backbone == 'VGG16':
            new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        else:
            new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=[7, 7], stride=[2, 2], padding=[3, 3], bias=False)
        
        # Initialize the weights for the 2 channels
        with torch.no_grad():
            # Initialize the first channel (depth) with the mean of the original weights
            new_conv1.weight[:, :1, :, :] = conv1.weight.mean(dim=1, keepdim=True)
            # Initialize the second channel (intensity) with zeros
            new_conv1.weight[:, 1:, :, :] = conv1.weight.mean(dim=1, keepdim=True)
        
        cosplace.backbone[0] = new_conv1
        self.model = cosplace

    def forward(self, input):
        out = self.model(input)
        return out

    
class SemanticDepthIntensityCosplace(nn.Module):
    def __init__(self, input_channels=5, backbone='ResNet101', output_dim=512):
        super().__init__()
        cosplace = torch.hub.load("gmberton/cosplace", "get_trained_model", backbone=backbone, fc_output_dim=output_dim)
        
        # Replace the first convolutional layer to accept 5 channels (3 semantic + 1 depth + 1 intensity)
        conv1 = cosplace.backbone[0]
        if backbone == 'VGG16':
            new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        else:
            new_conv1 = nn.Conv2d(in_channels=input_channels, out_channels=64, kernel_size=[7, 7], stride=[2, 2], padding=[3, 3], bias=False)
        
        # Initialize the weights for the 5 channels
        with torch.no_grad():
            # Copy the original weights for the first 3 channels (semantic)
            new_conv1.weight[:, :3, :, :] = conv1.weight[:, :3, :, :]
            # Initialize the 4th channel (depth) with the mean of the original weights
            new_conv1.weight[:, 3:4, :, :] = conv1.weight.mean(dim=1, keepdim=True)
            # Initialize the 5th channel (intensity) with zeros
            new_conv1.weight[:, 4:, :, :] = conv1.weight.mean(dim=1, keepdim=True)
        
        cosplace.backbone[0] = new_conv1
        self.model = cosplace
    
    def forward(self, input):
        out = self.model(input)
        return out


class DepthCosplace_no_pretrained(nn.Module):
    def __init__(self, output_dim=512):
        super().__init__()
        from torchvision.models import resnet101
        self.backbone = resnet101(pretrained=False)
        new_conv1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=[7, 7],
                                            stride=[2, 2], padding=[3, 3], bias=False)
        self.backbone.conv1 = new_conv1
        
        self.backbone.avgpool = nn.Identity() 
        self.backbone.fc = nn.Identity() 
        self.aggregation = nn.Sequential(
            L2Norm(),
            GeM(),
            Flatten(),
            nn.Linear(2048, output_dim),
            L2Norm()
        )

    def forward(self, x):
        out = self.backbone(x)
        out = self.aggregation(out)

        return out
    
class L2Norm(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, p=2.0, dim=self.dim)


class Flatten(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        assert x.shape[2] == x.shape[3] == 1, f"{x.shape[2]} != {x.shape[3]} != 1"
        return x[:, :, 0, 0]


class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = torch.nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return gem(x, p=self.p, eps=self.eps)


def gem(x, p=3, eps=1e-6):
    return F.avg_pool2d(x.clamp(min=eps).pow(p), (x.size(-2), x.size(-1))).pow(1. / p)
    

if __name__ == "__main__":

    model = DepthCosplace(backbone='ResNet152', output_dim=1024)
    print(model)
    from thop import profile
    input = torch.randn(1, 1, 1024, 64)
    flops, params = profile(model, inputs=(input, ))
    print(f" ####Model: CosPlace, FLOPs: {flops/ 1e9} G, Parameters: {params}")
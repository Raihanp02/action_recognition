import torchvision.models as models
import torch.nn as nn
from .temporal_shift_block import TemporalShift

def make_tsm_resnet(num_classes=400, n_segment=8, n_div=8):
    backbone = models.resnet50(pretrained=True)

    # Wrap each layer's first BasicBlock/Bottleneck with TSM
    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        layer = getattr(backbone, layer_name)
        for i, block in enumerate(layer):
            # Wrap the first conv in each block
            layer[i] = TemporalShiftBlock(block, n_segment, n_div)

    # Replace final FC layer
    backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    return backbone


class TemporalShiftBlock(nn.Module):
    def __init__(self, block, n_segment, n_div):
        super().__init__()
        self.block = block
        self.shift = TemporalShift(nn.Identity(), n_segment, n_div)

    def forward(self, x):
        x = self.shift(x)      # shift channels temporally
        return self.block(x)   # pass through original block
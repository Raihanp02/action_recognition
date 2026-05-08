import torchvision.models as models
import torch.nn as nn

from training.train_pipeline.tsm.model_class.tsm_wrapper import TemporalShiftBlock

class OfficialTSM(nn.Module):
    def __init__(self, num_classes=400, n_segment=8, n_div=8):
        super().__init__()
        
        backbone = models.resnet50(weights=None)
        
        # Wrap blocks with TSM — matches official repo structure
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(backbone, layer_name)
            for i, block in enumerate(layer):
                layer[i] = TemporalShiftBlock(block, n_segment, n_div)
        
        # Official repo removes the original FC
        backbone.fc = nn.Identity()
        
        self.base_model = backbone
        self.new_fc = nn.Linear(2048, num_classes)   # matches 'new_fc' keys

    def forward(self, x):
        # x: (B*T, C, H, W)
        feat = self.base_model(x)                    # (B*T, 2048)
        return self.new_fc(feat)
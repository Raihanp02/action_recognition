import torch
import re
from collections import OrderedDict

class CheckpointerTSM:
    @staticmethod
    def load_model_from_checkpoint(path, model):
        checkpoint = torch.load(path)
        state_dict = checkpoint['state_dict']

        state_dict = CheckpointerTSM.remap_official_to_custom(state_dict)
        model.load_state_dict(state_dict, strict=False)  # allow missing keys for new_fc

        return model

    @staticmethod
    def remap_official_to_custom(state_dict):
        new_sd = OrderedDict()
        for k, v in state_dict.items():
            # 1. strip 'module.'
            k = k.replace("module.", "", 1)

            # 2. layer1.0.conv1.net.weight → layer1.0.block.conv1.weight
            k = re.sub(r'(layer\d+\.\d+)\.conv1\.net\.', r'\1.block.conv1.', k)

            # 3. layer1.0.bn1.* → layer1.0.block.bn1.*  (and conv2, bn2, conv3, bn3, downsample)
            k = re.sub(r'(layer\d+\.\d+)\.(bn1|conv2|bn2|conv3|bn3|downsample)\.', 
                    r'\1.block.\2.', k)

            new_sd[k] = v
        return new_sd
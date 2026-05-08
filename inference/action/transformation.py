from pytorchvideo.transforms import ApplyTransformToKey, Normalize
from torchvision.transforms import Compose, Lambda
import torch.nn.functional as F

class SlowFastTransormation:
    class Div255:
            def __call__(self, x):
                return x / 255.0

    class PackSlowFast:
        def __init__(self, alpha=4):
            self.alpha = alpha

        def __call__(self, x):
            return [x[:, ::self.alpha, ...], x]
        
    class ResizeNoAspect:
        def __init__(self, size=224):
            self.size = size

        def __call__(self, x):
            # x: (C, T, H, W)
            return F.interpolate(
                x.unsqueeze(0),  # (1, C, T, H, W)
                size=(x.shape[1], self.size, self.size),
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)
            
    def __init__(self, alpha=4):
        self.mean = [0.45, 0.45, 0.45]
        self.std = [0.225, 0.225, 0.225]
        self.transform = ApplyTransformToKey(
            key="video",
            transform=Compose([
                SlowFastTransormation.Div255(),
                Normalize(self.mean, self.std),
                self.ResizeNoAspect(size=224),      # ✅ FIXED resize
                SlowFastTransormation.PackSlowFast(alpha),
            ]),
        )
        
    def __call__(self, x):
        return self.transform(x)

    

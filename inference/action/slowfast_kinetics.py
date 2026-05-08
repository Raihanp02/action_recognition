# src/detection/action_detector.py

from pyexpat import model
import torch
import numpy as np
from collections import deque
from pytorchvideo.models.hub import slowfast_r50
from .transformation import SlowFastTransormation
import torch.nn as nn

try:
    PYTORCHVIDEO_AVAILABLE = True
except ImportError:
    PYTORCHVIDEO_AVAILABLE = False
    print("[WARNING] pytorchvideo not installed. Run: pip install pytorchvideo")


class ActionDetector:

    labels = {
        0: "normal",
        1: "suspicious"
    }

    def __init__(
        self, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), frame_buffer_size=32, inference_interval=8, debug=False, transformation = SlowFastTransormation()
    ):
        self.device = device
        self.frame_buffer_size = frame_buffer_size
        self.inference_interval = inference_interval
        self.debug = debug

        self.frame_buffers = {}
        self.action_results = {}
        self.action_history = {}  
        self.frame_count = 0

        self.model = None
        self.model_loaded = False

        self.transformation = transformation

        if PYTORCHVIDEO_AVAILABLE:
            self._load_model()
        else:
            print("[ACTION] SlowFast disabled - pytorchvideo not available")

    def _load_model(self, finetuned_path=None):
        """Load SlowFast R50 detection model"""
        try:
            print("[ACTION] Loading SlowFast AVA model...")
            num_classes = 2  # MUST match training

            self.model = slowfast_r50(pretrained=False)

            # Replace classification head
            self.model.blocks[-1].proj = nn.Linear(2304, num_classes)
            state_dict = torch.load(r"C:\Users\AQI\learning\slowfast\training\result\slowfast_head.pth", map_location="cpu")
            self.model.blocks[-1].load_state_dict(state_dict)

            self.model = self.model.to(self.device)
            self.model.eval()
            self.model_loaded = True
            print(
                f"[ACTION] SlowFast model loaded (inference every {self.inference_interval} frames)"
            )
        except Exception as e:
            print(f"[ACTION] Failed to load SlowFast model: {e}")
            import traceback

            traceback.print_exc()
            self.model_loaded = False

    def preprocess(self, frames):
        # frames: List[np.ndarray] of shape (H, W, 3)
        clip = np.stack(frames, axis=0)           # (T, H, W, 3)
        clip = torch.from_numpy(clip).permute(3, 0, 1, 2).float()  # (3, T, H, W)
        sample = {
            "video": clip
        }
        return self.transformation(sample)["video"]

    def detect(self, frames):
        with torch.no_grad():
            slow, fast = self.preprocess(frames)

            slow = slow.unsqueeze(0).to(self.device)  # (1, 3, Ts, 224, 224)
            fast = fast.unsqueeze(0).to(self.device)  # (1, 3, Tf, 224, 224)

            preds = self.model([slow, fast])
        action_label = self.labels[preds.argmax().item()]

        return action_label

from pytorchvideo.data import LabeledVideoDataset, make_clip_sampler
from pytorchvideo.data import LabeledVideoDataset
from torch.utils.data import DataLoader, Dataset
import csv
import numpy as np
import torch
import random
from pathlib import Path

class PoseDataset(Dataset):

    def __init__(self, samples, seq_len=30, stride=[1,2,3]):
        self.samples = samples
        self.seq_len = seq_len
        self.stride = stride

    def __len__(self):
        return len(self.samples)

    def random_sample(self, seq):

        stride = random.choice(self.stride)

        # total frames needed
        required_len = (self.seq_len - 1) * stride + 1

        max_start = len(seq) - required_len

        if max_start < 0:
            raise ValueError("Sequence too short")

        start = random.randint(0, max_start)

        clip = seq[start : start + required_len : stride]

        return clip

    def __getitem__(self, idx):

        path, label = self.samples[idx]

        seq = np.load(path)

        seq = self.random_sample(seq)

        x = torch.from_numpy(seq).float()

        y = torch.tensor(label)

        return x, y

class PoseVideoLoader:
    def __init__(self, class_map=None):
        self.CLASS_MAP = class_map if class_map is not None else {
            "walking": 0,
            "standing": 1,
            "sitting": 2,
        }

    def _parse_labeled_video_paths(self,path):
        labeled_video_paths = []
        for file_path in Path(path).glob("*.npy"):
            label = str(Path(file_path).parent.name)
            labeled_video_paths.append(
                (str(Path(file_path)), self.CLASS_MAP[label])
            )
        return labeled_video_paths

    def load_data(self, data_path, seq_len=90, stride=[],batch_size=8, num_workers=4, shuffle=True):

        # labeled_video_paths format: [(path, {"label": int}), ...]
        labeled_video_paths = PoseVideoLoader._parse_labeled_video_paths(data_path)

        dataset = PoseDataset(
            samples=labeled_video_paths,
            seq_len=seq_len,
            stride=[1,2,3]
        )

        loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=shuffle)

        return loader
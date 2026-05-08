from pytorchvideo.data import LabeledVideoDataset, make_clip_sampler
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    UniformTemporalSubsample,
    ShortSideScale,
    Normalize,
)
from torchvision.transforms import Compose, CenterCrop, Lambda
from torch.utils.data import DataLoader
import csv


class NormalizeVideo:
    def __call__(self, x):
        return x / 255.0
    
class TSMDataLoader:
    @staticmethod
    def _parse_labeled_video_paths(path):
        labeled_video_paths = []
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                labeled_video_paths.append(
                    (row["video_path"], {"label": int(row["label"])})
                )
        return labeled_video_paths

    @staticmethod
    def load_data(data_path, transform=None, clip_duration=2.0, batch_size=8, num_workers=4):
        # Define transforms
        if transform is None:
            transform = ApplyTransformToKey(
                key="video",
                transform=Compose([
                    UniformTemporalSubsample(8),        # n_segment=8 frames
                    NormalizeVideo(),     # normalize to [0,1]
                    Normalize([0.45, 0.45, 0.45],
                            [0.225, 0.225, 0.225]),
                    ShortSideScale(size=256),
                    ])
                )

        # labeled_video_paths format: [(path, {"label": int}), ...]
        labeled_video_paths = TSMDataLoader._parse_labeled_video_paths(data_path)

        dataset = LabeledVideoDataset(
            labeled_video_paths=labeled_video_paths,
            clip_sampler=make_clip_sampler("random", clip_duration),  # clips of specified duration
            transform=transform,
            decode_audio=False,
        )

        loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

        return loader

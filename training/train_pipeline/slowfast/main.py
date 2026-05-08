import torch
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    UniformTemporalSubsample,
    Normalize,
    RandomShortSideScale,
)
from torchvision.transforms import Compose, Lambda
from pytorchvideo.data.encoded_video import EncodedVideo
from pytorchvideo.models.hub import slowfast_r50
import torch.nn as nn
from pytorchvideo.data import LabeledVideoDataset
from pytorchvideo.data.clip_sampling import RandomClipSampler

from torch.utils.data import DataLoader
import os
import csv


mean = [0.45, 0.45, 0.45]
std = [0.225, 0.225, 0.225]

def parse_labeled_video_paths(path):
    labeled_video_paths = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            labeled_video_paths.append(
                (row["video_path"], {"label": int(row["label"])})
            )
    return labeled_video_paths

class Div255:
    def __call__(self, x):
        return x / 255.0

class PackSlowFast:
    def __init__(self, alpha=4):
        self.alpha = alpha

    def __call__(self, x):
        return [x[:, ::self.alpha, ...], x]

def slowfast_transform(num_frames=32, alpha=4):
    return ApplyTransformToKey(
        key="video",
        transform=Compose([
            UniformTemporalSubsample(num_frames),
            Div255(),
            Normalize(mean, std),
            PackSlowFast(alpha),
        ]),
    )

def main():
    train_paths = parse_labeled_video_paths("training/train_pipeline/train.csv")
    val_paths = parse_labeled_video_paths("training/train_pipeline/val.csv")

    train_dataset = LabeledVideoDataset(
        labeled_video_paths=train_paths,
        clip_sampler=RandomClipSampler(clip_duration=4.0),
        transform=slowfast_transform(),
    )

    val_dataset = LabeledVideoDataset(
        labeled_video_paths=val_paths,
        clip_sampler=RandomClipSampler(clip_duration=4.0),
        transform=slowfast_transform(),
    )

    num_classes = 2  # change this

    model = slowfast_r50(pretrained=True)
    model.blocks[-1].proj = nn.Linear(2304, num_classes)

    model = model.cuda()

    train_loader = DataLoader(train_dataset, batch_size=4, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, num_workers=0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for epoch in range(10):
        model.train()
        for batch in train_loader:
            video, label = batch["video"], batch["label"]
            video = [v.cuda() for v in video]
            label = label.cuda()

            out = model(video)
            loss = criterion(out, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch} loss {loss.item():.4f}")

    os.makedirs("result", exist_ok=True)
    torch.save(
    model.blocks[-1].state_dict(),
    "result/slowfast_head.pth"
)

if __name__ == "__main__":
    main()
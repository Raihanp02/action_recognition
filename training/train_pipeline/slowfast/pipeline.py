import torch
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    UniformTemporalSubsample,
    Normalize,
    RandomShortSideScale,
    RandomCrop,
)
from torchvision.transforms import Compose, Lambda
from pytorchvideo.data.encoded_video import EncodedVideo

mean = [0.45, 0.45, 0.45]
std = [0.225, 0.225, 0.225]

def slowfast_transform(num_frames=32, alpha=4):
    return Compose([
        UniformTemporalSubsample(num_frames),
        Lambda(lambda x: x / 255.0),
        Normalize(mean, std),
        Lambda(lambda x: (
            x[:, ::alpha, ...],  # slow pathway
            x                      # fast pathway
        ))
    ])

from pytorchvideo.data import LabeledVideoDataset
from pytorchvideo.data.clip_sampling import RandomClipSampler

train_dataset = LabeledVideoDataset(
    data_path="dataset/train",
    clip_sampler=RandomClipSampler(clip_duration=2.0),
    transform=slowfast_transform(),
)

val_dataset = LabeledVideoDataset(
    data_path="dataset/val",
    clip_sampler=RandomClipSampler(clip_duration=2.0),
    transform=slowfast_transform(),
)

from pytorchvideo.models.hub import slowfast_r50
import torch.nn as nn

num_classes = 2  # change this

model = slowfast_r50(pretrained=True)
model.blocks[-1].proj = nn.Linear(2304, num_classes)

model = model.cuda()

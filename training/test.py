import os
import csv

DATASET_ROOT = "C:\\Users\\AQI\\learning\\slowfast\\training\\train_pipeline\\dataset\\val"   # change this
OUTPUT_CSV = "val.csv"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

classes = sorted([
        d for d in os.listdir(DATASET_ROOT)
        if os.path.isdir(os.path.join(DATASET_ROOT, d))
    ])

print(classes)
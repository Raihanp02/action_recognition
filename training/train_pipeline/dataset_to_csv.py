
import os
import csv
from training.BASE_DIR import BASE_DIR
from pathlib import Path

# ======================
# CONFIG
# ======================
DATASET_ROOT = BASE_DIR / "dataset" / "dataset" /"train"   # change this
OUTPUT_CSV = BASE_DIR / "dataset" / "train.csv"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# ======================
# SCRIPT
# ======================
def main():
    classes = sorted([
        d for d in os.listdir(DATASET_ROOT)
        if os.path.isdir(os.path.join(DATASET_ROOT, d))
    ])

    class_to_label = {cls: idx for idx, cls in enumerate(classes)}

    print("Class mapping:")
    for cls, idx in class_to_label.items():
        print(f"  {cls} -> {idx}")

    rows = []

    for cls in classes:
        cls_dir = os.path.join(DATASET_ROOT, cls)
        label = class_to_label[cls]

        for root, _, files in os.walk(cls_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in VIDEO_EXTS:
                    video_path = os.path.join(root, file)
                    rows.append([video_path, label])

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_path", "label"])
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} samples to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

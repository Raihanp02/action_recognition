from training.train_pipeline.tsm.model_class.tsm_official import OfficialTSM
from training.train_pipeline.tsm.model_class.checkpointer import CheckpointerTSM
from training.train_pipeline.tsm.data_loader import TSMDataLoader
from training.train_pipeline.tsm.train import TSMTrainer
from torch.optim import SGD
import torch.nn as nn

from training.BASE_DIR import BASE_DIR

def main():
    # Load data
    train_loader = TSMDataLoader.load_data(BASE_DIR / "dataset" / "train.csv", batch_size=8, num_workers=0)
    val_loader = TSMDataLoader.load_data(BASE_DIR / "dataset" / "val.csv", batch_size=8, num_workers=0)

    # Initialize model
    model = OfficialTSM()  # change num_classes as needed

    # Load pretrained weights (optional)
    model = CheckpointerTSM.load_model_from_checkpoint(BASE_DIR  / "train_pipeline" / "tsm" / "pytorch_model" / "TSM_kinetics_RGB_resnet50_shift8_blockres_avg_segment8_e100_dense.pth", model)

    # Replace final layer for our num_classes (e.g., 2 for binary classification)
    model.new_fc = nn.Linear(2048, 2)  # change num_classes as needed   

    # Train
    trainer = TSMTrainer(model, train_loader, val_loader, epochs=10, optimizer=SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4), freeze_all_but_fc=True)
    trainer.train()

if __name__ == "__main__":
    main()
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn as nn
import torch

import os
from pathlib import Path

from training.BASE_DIR import BASE_DIR

class TSMTrainer:
    def __init__(self, model, train_loader, val_loader=None, test_loader=None, optimizer=None, criterion=None, scheduler=None, epochs=50, device='cuda', freeze_all_but_fc=False):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.device = device
        self.optimizer = (optimizer or SGD([
                                {'params': model.fc.parameters(), 'lr': 0.01},
                                {'params': [p for n, p in model.named_parameters()
                                            if 'fc' not in n], 'lr': 0.001}
                            ], momentum=0.9, weight_decay=1e-4))
        self.criterion = (criterion or nn.CrossEntropyLoss())
        self.scheduler = (scheduler or CosineAnnealingLR(self.optimizer, T_max=epochs))

        if freeze_all_but_fc:
            # Freeze all
            for param in self.model.parameters():
                param.requires_grad = False

            # Unfreeze only head
            for param in self.model.new_fc.parameters():
                param.requires_grad = True

    def train(self):
        model = self.model.to(self.device)

        # Common TSM training: lower LR for backbone, higher for new layers
        optimizer = self.optimizer

        for epoch in range(self.epochs):
            model.train()
            for batch in self.train_loader:
                clips = batch["video"].to(self.device)
                labels = batch["label"].to(self.device)
                # clips: (B, T, C, H, W) → merge batch & time
                B, C, T, H, W = clips.shape

                # ✅ must permute first to move T next to B
                clips = clips.permute(0, 2, 1, 3, 4)        # (B, C, T, H, W) → (B, T, C, H, W)
                clips = clips.reshape(B * T, C, H, W)        # (B, T, C, H, W) → (B*T, C, H, W)

                optimizer.zero_grad()
                outputs = model(clips)           # (B*T, num_classes) → pool over T
                outputs = outputs.view(B, T, -1).mean(dim=1)  # temporal avg pool
                loss = self.criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            self.scheduler.step()
            if self.val_loader is not None:
                val_acc = self.evaluate(model, self.val_loader, self.device)
                print(f"Epoch {epoch+1}/{self.epochs} | Val Acc: {val_acc:.3f}")

        if self.test_loader is not None:
            test_acc = self.evaluate(model, self.test_loader, self.device)
            print(f"Test Acc: {test_acc:.3f}")

        self.save_checkpoint(self.model)

    def evaluate(self, model, loader, device):
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in loader:
                clips = batch["video"].to(self.device)
                labels = batch["label"].to(self.device)
                # clips: (B, T, C, H, W) → merge batch & time
                B, C, T, H, W = clips.shape

                # ✅ must permute first to move T next to B
                clips = clips.permute(0, 2, 1, 3, 4)        # (B, C, T, H, W) → (B, T, C, H, W)
                clips = clips.reshape(B * T, C, H, W)        # (B, T, C, H, W) → (B*T, C, H, W)

                out = model(clips).view(B, T, -1).mean(1)
                correct += (out.argmax(1) == labels).sum().item()
                total += B
        return correct / total
    
    def save_checkpoint(self, model, path="result/tsm_head.pth"):
        os.makedirs((BASE_DIR / path).parent, exist_ok=True)
        torch.save({"state_dict": model.state_dict()}, BASE_DIR / path)
        print(f"Checkpoint saved to {BASE_DIR / path}")
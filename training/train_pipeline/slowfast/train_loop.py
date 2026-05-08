import torch
from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size=4, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=4, num_workers=4)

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

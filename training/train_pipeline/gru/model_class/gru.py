import torch
import torch.nn as nn

class ActionGRU(nn.Module):
    def __init__(
        self,
        input_size=51,
        hidden_size=128,
        num_layers=2,
        num_classes=3
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):

        # x shape:
        # (batch, seq_len, features)

        out, hidden = self.gru(x)

        # take last timestep
        out = out[:, -1, :]

        out = self.fc(out)

        return out
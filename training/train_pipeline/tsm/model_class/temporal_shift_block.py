import torch
import torch.nn as nn

class TemporalShift(nn.Module):
    def __init__(self, net, n_segment=8, n_div=8, inplace=False):
        super().__init__()
        self.net = net
        self.n_segment = n_segment
        self.fold_div = n_div  # 1/n_div channels will be shifted
        self.inplace = inplace

    def forward(self, x):
        x = self.shift(x, self.n_segment, self.fold_div, self.inplace)
        return self.net(x)

    @staticmethod
    def shift(x, n_segment, fold_div, inplace=False):
        nt, c, h, w = x.size()
        n_batch = nt // n_segment
        x = x.view(n_batch, n_segment, c, h, w)

        fold = c // fold_div
        if inplace:
            out = x.clone()  # inplace version
        else:
            out = torch.zeros_like(x)

        # Shift forward (past → present)
        out[:, 1:, :fold] = x[:, :-1, :fold]
        # Shift backward (future → present)
        out[:, :-1, fold:2*fold] = x[:, 1:, fold:2*fold]
        # No shift for remaining channels
        out[:, :, 2*fold:] = x[:, :, 2*fold:]

        return out.view(nt, c, h, w)
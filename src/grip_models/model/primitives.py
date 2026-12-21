"""Shared projections and transitions for the Evoformer blocks."""

from torch import nn
from torch.nn import functional as F


class Linear(nn.Module):
    """Keep the nested linear parameter names used by GRIP checkpoints."""

    def __init__(self, dim_in, dim_out, *, bias=True):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out, bias=bias)

    def forward(self, x):
        return self.linear(x)


class Transition(nn.Module):
    def __init__(self, channels, expansion=2):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.linear1 = Linear(channels, channels * expansion)
        self.linear2 = Linear(channels * expansion, channels)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(self.norm(x))))

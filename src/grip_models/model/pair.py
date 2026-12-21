"""Incoming and outgoing triangle multiplication."""

import torch
from torch import nn

from .primitives import Linear


class _TriangleMultiplication(nn.Module):
    def __init__(self, z_dim, c=32):
        super().__init__()
        self.z_dim = z_dim
        self.norm = nn.LayerNorm(z_dim)
        self.onorm = nn.LayerNorm(c)
        self.alinear = Linear(z_dim, c)
        self.blinear = Linear(z_dim, c)
        self.aglinear = Linear(z_dim, c)
        self.bglinear = Linear(z_dim, c)
        self.glinear = Linear(z_dim, z_dim)
        self.olinear = Linear(c, z_dim)

    def forward(self, z):
        z = self.norm(z)
        a = self.alinear(z) * torch.sigmoid(self.aglinear(z))
        b = self.blinear(z) * torch.sigmoid(self.bglinear(z))
        o = torch.einsum(self.equation, a, b)
        o = self.onorm(o)
        o = self.olinear(o)
        o = o * torch.sigmoid(self.glinear(z))
        return o


class TriOut(_TriangleMultiplication):
    equation = "oilc,ojlc->oijc"


class TriIn(_TriangleMultiplication):
    equation = "olic,oljc->oijc"

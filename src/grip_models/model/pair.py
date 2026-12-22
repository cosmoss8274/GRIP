"""Pairwise triangle multiplication and optional triangle self-attention updates."""

import math

import torch
from torch import nn
from torch.nn import functional as F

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
    """Outgoing triangle multiplication update."""

    equation = "oilc,ojlc->oijc"


class TriIn(_TriangleMultiplication):
    """Incoming triangle multiplication update."""

    equation = "olic,oljc->oijc"


class _TriangleAttention(nn.Module):
    """Gated multi-head triangle self-attention over pairwise representations."""

    def __init__(self, z_dim, n_head=4, c=16, *, starting=True):
        super().__init__()
        self.n_head = n_head
        self.c = c
        self.sq_c = 1.0 / math.sqrt(c)
        self.starting = starting
        self.norm = nn.LayerNorm(z_dim)
        self.qlinear = Linear(z_dim, n_head * c, bias=False)
        self.klinear = Linear(z_dim, n_head * c, bias=False)
        self.vlinear = Linear(z_dim, n_head * c, bias=False)
        self.blinear = Linear(z_dim, n_head, bias=False)
        self.glinear = Linear(z_dim, n_head * c)
        self.olinear = Linear(n_head * c, z_dim)

    def forward(self, z):
        if not self.starting:
            z = z.transpose(1, 2)
        b, n, _, _ = z.shape
        z_norm = self.norm(z)
        q = self.qlinear(z_norm).reshape(b, n, n, self.n_head, self.c)
        k = self.klinear(z_norm).reshape(b, n, n, self.n_head, self.c)
        v = self.vlinear(z_norm).reshape(b, n, n, self.n_head, self.c)
        bias = self.blinear(z_norm)  # [B, N, N, H]
        g = torch.sigmoid(self.glinear(z_norm)).reshape(b, n, n, self.n_head, self.c)
        att = torch.einsum("bijhc,bikhc->bijkh", q, k) * self.sq_c + bias[:, None, :, :, :]
        att = F.softmax(att, dim=3)
        o = torch.einsum("bijkh,bikhc->bijhc", att, v) * g
        out = self.olinear(o.reshape(b, n, n, -1))
        if not self.starting:
            out = out.transpose(1, 2)
        return out


class TriAttStart(_TriangleAttention):
    """Triangle self-attention around the starting node (Algorithm 1)."""

    def __init__(self, z_dim, n_head=4, c=16):
        super().__init__(z_dim, n_head=n_head, c=c, starting=True)


class TriAttEnd(_TriangleAttention):
    """Triangle self-attention around the ending node (Algorithm 1)."""

    def __init__(self, z_dim, n_head=4, c=16):
        super().__init__(z_dim, n_head=n_head, c=c, starting=False)

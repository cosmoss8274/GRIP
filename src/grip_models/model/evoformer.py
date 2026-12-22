"""Evoformer sequence-pair trunk for the GRIP energy network."""

from torch import nn

from . import msa, pair
from .primitives import Transition


class EvoBlock(nn.Module):
    """Single sequence-pair update block with row attention, outer product and triangle updates."""

    def __init__(self, m_dim, z_dim):
        super().__init__()
        self.msa_row = msa.MSARow(m_dim, z_dim)
        self.msa_trans = Transition(m_dim)
        self.msa_opm = msa.MSAOPM(m_dim, z_dim)
        self.pair_triout = pair.TriOut(z_dim)
        self.pair_triin = pair.TriIn(z_dim)
        self.pair_trans = Transition(z_dim)

    def forward(self, m, z):
        m = m + self.msa_row(m, z)
        m = m + self.msa_trans(m)
        z = z + self.msa_opm(m)
        z = z + self.pair_triout(z)
        z = z + self.pair_triin(z)
        z = z + self.pair_trans(z)
        return m, z


class Evoformer(nn.Module):
    """Stack of ``num_layers`` EvoBlock modules (e.g. 4 or 16 for published checkpoints)."""

    def __init__(self, m_dim, z_dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.evos = nn.ModuleList([EvoBlock(m_dim, z_dim) for _ in range(self.num_layers)])

    def forward(self, m, z):
        for block in self.evos:
            m, z = block(m, z)
        return m, z

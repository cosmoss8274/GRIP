"""Evoformer sequence-pair stack for the GRIP energy model."""

from torch import nn

from . import msa, pair
from .primitives import Transition


class EvoBlock(nn.Module):
    """Evoformer block updating sequence and pairwise representations.

    Triangle self-attention (``TriAttStart``/``TriAttEnd``) is disabled by
    default to reduce memory usage, retaining outgoing and incoming triangle
    multiplications (``TriOut``/``TriIn``).
    """

    def __init__(self, m_dim, z_dim, *, use_triangle_attention=False):
        super().__init__()
        self.use_triangle_attention = bool(use_triangle_attention)
        self.msa_row = msa.MSARow(m_dim, z_dim)
        self.msa_trans = Transition(m_dim)
        self.msa_opm = msa.MSAOPM(m_dim, z_dim)
        self.pair_triout = pair.TriOut(z_dim)
        self.pair_triin = pair.TriIn(z_dim)
        # Optional triangle self-attention (disabled by default for memory efficiency).
        if self.use_triangle_attention:
            self.pair_triatt_start = pair.TriAttStart(z_dim)
            self.pair_triatt_end = pair.TriAttEnd(z_dim)
        else:
            self.pair_triatt_start = None
            self.pair_triatt_end = None
        self.pair_trans = Transition(z_dim)

    def forward(self, m, z):
        m = m + self.msa_row(m, z)
        m = m + self.msa_trans(m)
        z = z + self.msa_opm(m)
        z = z + self.pair_triout(z)
        z = z + self.pair_triin(z)
        if self.use_triangle_attention:
            z = z + self.pair_triatt_start(z)
            z = z + self.pair_triatt_end(z)
        z = z + self.pair_trans(z)
        return m, z


class Evoformer(nn.Module):
    """Stack of ``num_layers`` EvoBlock modules (e.g., 4 default or 16 deep)."""

    def __init__(self, m_dim, z_dim, num_layers=4, *, use_triangle_attention=False):
        super().__init__()
        self.num_layers = num_layers
        self.use_triangle_attention = bool(use_triangle_attention)
        self.evos = nn.ModuleList(
            [
                EvoBlock(m_dim, z_dim, use_triangle_attention=self.use_triangle_attention)
                for _ in range(self.num_layers)
            ]
        )

    def forward(self, m, z):
        for block in self.evos:
            m, z = block(m, z)
        return m, z

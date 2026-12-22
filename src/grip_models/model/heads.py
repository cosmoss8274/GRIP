"""Single-site field, symmetric Potts coupling and pseudo-likelihood loss heads."""

import functools
from collections import OrderedDict

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from ..data import restypes_with_x
from .layers import LayerNorm


def canonicalize_pair_couplings(pair_logits, n_classes):
    """Reshape pairwise couplings to [B, L, L, A, A] with exact symmetry and zero diagonal.

    Enforces e_ij(a, b) = e_ji(b, a) and e_ii(a, b) = 0, matching the conditional
    Potts Markov random field parameterization (Methods, Eqs. 4-7).
    """
    if pair_logits.ndim == 4:
        batch_size, length_i, length_j, flat_classes = pair_logits.shape
        if length_i != length_j or flat_classes != n_classes * n_classes:
            raise ValueError(
                "Pair logits must match both peptide site axes and the residue alphabet."
            )
        couplings = pair_logits.reshape(batch_size, length_i, length_j, n_classes, n_classes)
    elif pair_logits.ndim == 5:
        batch_size, length_i, length_j, classes_a, classes_b = pair_logits.shape
        if length_i != length_j or classes_a != n_classes or classes_b != n_classes:
            raise ValueError(
                "Pair logits must match both peptide site axes and the residue alphabet."
            )
        couplings = pair_logits
    else:
        raise ValueError("Pair logits must have 4 or 5 dimensions.")

    sym = 0.5 * (couplings + couplings.permute(0, 2, 1, 4, 3))
    off_diag = ~torch.eye(length_i, device=sym.device, dtype=torch.bool)
    return sym * off_diag[None, :, :, None, None]


def conditional_pair_logits(seq_logits, pair_logits, labels):
    """Compute exact conditional pairwise log-potentials -E_ij(a, b | x_{\\{i,j\\}}, s, z).

    For each ordered pair (i, j) with i != j and candidate residue pair (a, b):
        -E_ij(a, b | x_{\\{i,j\\}}, s, z)
            = h_i(a | s_i) + h_j(b | s_j) + e_ij(a, b | z_ij)
              + sum_{k not in {i, j}} [e_ik(a, x_k | z_ik) + e_jk(b, x_k | z_jk)].

    Returns a tensor of shape [B, L, L, A, A] (Manuscript Eqs. 5-7).
    """
    if seq_logits.ndim == 4:
        seq_logits = seq_logits.squeeze(1)
    if seq_logits.ndim != 3:
        raise ValueError("Sequence logits must have shape [B, L, A] or [B, 1, L, A].")
    batch_size, length, n_classes = seq_logits.shape
    if length == 0 or labels.shape != (batch_size, length):
        raise ValueError("Sequence logits and labels must describe the same nonempty peptide.")

    couplings = canonicalize_pair_couplings(pair_logits, n_classes)
    if couplings.shape[0] != batch_size or couplings.shape[1] != length:
        raise ValueError("Pair logits must match the batch and peptide length of sequence logits.")

    # Gather e_ik(a, x_k) for all i, k, a using observed x_k along the last axis.
    x_k = labels.long().view(batch_size, 1, length, 1, 1).expand(-1, length, -1, n_classes, 1)
    e_with_obs = torch.gather(couplings, dim=4, index=x_k).squeeze(-1)  # [B, L, L, A]

    # Because e_ii == 0, sum_k e_ik(a, x_k) - e_ij(a, x_j) == sum_{k not in {i, j}} e_ik(a, x_k).
    total_context = e_with_obs.sum(dim=2)  # [B, L, A]
    field_i = (seq_logits + total_context).unsqueeze(2) - e_with_obs  # [B, L, L, A]
    # By symmetry e_jk(b, x_k) = e_jk(b, x_k), transposing (i, j) yields site-j context for (i, j).
    field_j = field_i.transpose(1, 2)  # [B, L, L, A]
    return field_i.unsqueeze(-1) + field_j.unsqueeze(-2) + couplings


class SeqHead(nn.Module):
    """Single-site Potts field head h_i(a | s_i)."""

    def __init__(self, config, num_in_channel):
        super().__init__()
        self.norm = LayerNorm(num_in_channel)
        self.proj = nn.Linear(num_in_channel, len(restypes_with_x), bias=True)
        self.config = config

    def forward(self, headers, representations, batch):
        x = self.norm(representations["seq"])
        logits = self.proj(x)
        return {"logits": logits}


class PairHead(nn.Module):
    """Symmetric Potts pairwise coupling head e_ij(a, b | z_ij) with zero self-couplings."""

    def __init__(self, config, num_in_channel):
        super().__init__()
        self.num_token = len(restypes_with_x)
        self.norm = LayerNorm(num_in_channel)
        self.proj = nn.Linear(num_in_channel, self.num_token * self.num_token, bias=True)
        self.config = config

    def forward(self, headers, representations, batch):
        x = self.norm(representations["pair"])
        logits = self.proj(x)
        couplings = canonicalize_pair_couplings(logits, self.num_token)
        flat = rearrange(couplings, "b i j a c -> b i j (a c)")
        return {"logits": flat}


class LossHead(nn.Module):
    """Composite single-site and Potts pairwise pseudo-likelihood objective (Eq. 8).

    L = L_h + L_e + lambda_1 * ||theta||_1 + lambda_2 * ||theta||_2^2,
    where theta = {h, e} are the single-site fields and upper-triangular pairwise
    couplings, L_h is the summed single-site negative log-likelihood and L_e is the
    pairwise pseudo-likelihood over all unordered pairs 1 <= i < j <= L (Eqs. 4-8).
    """

    def __init__(self, config, num_in_channel):
        super().__init__()
        self.l1_weight = getattr(config, "l1_weight", 0.01)
        self.l2_weight = getattr(config, "l2_weight", 0.01)

    def _compute_single_loss(self, logits, labels):
        """Batch-averaged single-site negative log-likelihood L_h."""
        batch_size = labels.shape[0]
        return (
            F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.long().reshape(-1),
                reduction="sum",
            )
            / batch_size
        )

    def _compute_pair_loss(self, pair_logits, seq_logits, labels):
        """Batch-averaged exact pairwise pseudo-likelihood L_e over 1 <= i < j <= L."""
        if seq_logits.ndim == 4:
            seq_logits = seq_logits.squeeze(1)
        batch_size, length, n_classes = seq_logits.shape
        cond_logits = conditional_pair_logits(seq_logits, pair_logits, labels)
        if length < 2:
            return cond_logits.sum() * 0.0

        pair_mask = torch.triu(
            torch.ones(length, length, device=cond_logits.device, dtype=torch.bool),
            diagonal=1,
        )[None].expand(batch_size, -1, -1)
        pair_targets = labels.long().unsqueeze(2) * n_classes + labels.long().unsqueeze(1)
        valid_logits = cond_logits[pair_mask].reshape(-1, n_classes * n_classes)
        valid_targets = pair_targets[pair_mask].reshape(-1)
        return F.cross_entropy(valid_logits, valid_targets, reduction="sum") / batch_size

    def _compute_regularization(self, seq_logits, pair_logits):
        """L1 and squared-L2 parameter regularization on theta = {h, e} (Eq. 8)."""
        if seq_logits.ndim == 4:
            seq_logits = seq_logits.squeeze(1)
        batch_size, length, n_classes = seq_logits.shape
        couplings = canonicalize_pair_couplings(pair_logits, n_classes)
        h_l1 = seq_logits.abs().mean()
        h_l2 = (seq_logits**2).mean()
        if length >= 2:
            pair_mask = torch.triu(
                torch.ones(length, length, device=couplings.device, dtype=torch.bool),
                diagonal=1,
            )[None].expand(batch_size, -1, -1)
            upper_e = couplings[pair_mask]
            e_l1 = upper_e.abs().mean()
            e_l2 = (upper_e**2).mean()
        else:
            e_l1 = seq_logits.new_zeros(())
            e_l2 = seq_logits.new_zeros(())
        return self.l1_weight * (h_l1 + e_l1) + self.l2_weight * (h_l2 + e_l2)

    def forward(self, headers, representations, batch):
        """Return single-site, pairwise pseudo-likelihood, regularization and total losses."""
        seq_logits = headers["seqhead"]["logits"]
        pair_logits = headers["pairhead"]["logits"]
        labels = batch["aatype"]
        if seq_logits.ndim == 4:
            seq_logits = seq_logits.squeeze(1)
        if seq_logits.shape[:-1] != labels.shape:
            raise ValueError("Sequence logits and labels must have matching batch and site axes.")
        single = self._compute_single_loss(seq_logits, labels)
        pair = self._compute_pair_loss(pair_logits, seq_logits, labels)
        reg = self._compute_regularization(seq_logits, pair_logits)
        return {"single": single, "pair": pair, "reg": reg, "total": single + pair + reg}


class HeaderBuilder:
    @staticmethod
    def build(config, seq_channel, pair_channel, parent):
        heads_config = config.model.heads
        head_factory = OrderedDict(
            seqhead=functools.partial(SeqHead, num_in_channel=seq_channel),
            pairhead=functools.partial(PairHead, num_in_channel=pair_channel),
            losshead=functools.partial(LossHead, num_in_channel=seq_channel),
        )
        heads = {}
        for head_name, h in head_factory.items():
            if hasattr(heads_config, head_name):
                head_config = getattr(heads_config, head_name)
                head = h(config=head_config)
                if isinstance(parent, nn.Module):
                    parent.add_module(head_name, head)
                heads[head_name] = head
        return heads

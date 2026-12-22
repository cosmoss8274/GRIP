"""Energy-guided binary binding classifier (GRIP-CLA)."""

import torch
from torch import nn

from .energy import BaseEnergyModel


class EnergyNormalization(nn.Module):
    """Normalize single-site and off-diagonal pairwise Potts energies by site/pair counts."""

    def forward(self, energies, batch):
        lengths = batch["epitope_lengths"].to(dtype=energies["single"].dtype)
        num_pairs = (lengths * (lengths - 1.0) / 2.0).clamp(min=1.0)
        single = energies["single"] / lengths
        pair = energies["pair"] / num_pairs
        return {"single": single, "pair": pair, "total": single + pair}


class ClassificationHead(nn.Module):
    """Classification MLP over normalized energies, site fields and off-diagonal pair couplings."""

    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Sequential(
            nn.Linear(465, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, energies, seq_logits, pair_logits):
        if seq_logits.ndim == 4:
            seq_logits = seq_logits.squeeze(1)
        batch_size, length, _ = seq_logits.shape
        energy_features = torch.stack(
            [energies["single"], energies["pair"], energies["total"]], dim=-1
        )
        sequence_features = seq_logits.mean(dim=1)
        if pair_logits.ndim == 5:
            pair_flat = pair_logits.reshape(batch_size, length, length, 441)
        else:
            pair_flat = pair_logits
        if length >= 2:
            off_diag = ~torch.eye(length, device=pair_flat.device, dtype=torch.bool)
            pair_features = pair_flat[:, off_diag, :].mean(dim=1)
        else:
            pair_features = pair_flat.new_zeros((batch_size, 441))
        features = torch.cat([energy_features, sequence_features, pair_features], dim=-1)
        return self.classifier(self.dropout(features)).squeeze(-1)


class ClassifierModel(BaseEnergyModel):
    """GRIP-CLA: energy-guided binary binding classifier fine-tuned from GRIP-Energy."""

    def __init__(self, config):
        super().__init__(config)
        self.energy_head = EnergyNormalization()
        self.classification_head = ClassificationHead()

    def forward(self, batch):
        outputs = super().forward(batch, compute_loss=False, compute_energy=True)
        normalized = self.energy_head(outputs["energies"], batch)
        logit = self.classification_head(
            normalized, outputs["seqhead_pred"], outputs["pairhead_pred"]
        )
        outputs.update(normalized_energies=normalized, logit=logit, score=torch.sigmoid(logit))
        return outputs

"""Analytical and optimization tests for two-stage REMC peptide design (Algorithm 2)."""

import unittest

import numpy as np
import torch

from grip_models import BaseEnergyModel, REMCConfig, design_peptides, potts_energy
from grip_models.design import AMINO_ACIDS, _delta_energy, _sequence_energy


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1234)
        self.length = 5
        self.fields = self.rng.normal(size=(self.length, 21))
        raw_couplings = self.rng.normal(scale=0.3, size=(self.length, self.length, 21, 21))
        self.couplings = raw_couplings

    def test_potts_energy_matches_base_energy_model_exactly(self):
        sequence = "ARNDQ"
        indices = torch.tensor([[AMINO_ACIDS.index(aa) for aa in sequence]])
        seq_t = torch.tensor(self.fields, dtype=torch.float64).unsqueeze(0)
        pair_t = torch.tensor(self.couplings, dtype=torch.float64).unsqueeze(0)

        model_e = BaseEnergyModel.calculate_energies(
            {"seqhead": {"logits": seq_t}, "pairhead": {"logits": pair_t}},
            {},
            {"aatype": indices},
        )
        design_e = potts_energy(sequence, seq_t, pair_t)
        for key in ("single", "pair", "total"):
            self.assertAlmostEqual(design_e[key], model_e[key].item(), places=12)

    def test_incremental_delta_energy_matches_full_recomputation(self):
        h = self.fields[:, :20]
        raw = self.couplings[:, :, :20, :20]
        e = 0.5 * (raw + np.transpose(raw, (1, 0, 3, 2)))
        for idx in range(self.length):
            e[idx, idx] = 0.0
        seq = [0, 3, 7, 12, 19]
        base = _sequence_energy(seq, h, e)
        for pos in range(self.length):
            for new_aa in (0, 5, 14, 19):
                delta = _delta_energy(seq, pos, new_aa, h, e)
                alt = list(seq)
                alt[pos] = new_aa
                expected = _sequence_energy(alt, h, e) - base
                self.assertAlmostEqual(delta, expected, places=12)

    def test_remc_finds_planted_ground_state_and_is_deterministic(self):
        target = "YLMVF"
        fields = np.zeros((5, 20), dtype=np.float64)
        couplings = np.zeros((5, 5, 20, 20), dtype=np.float64)
        for i, aa in enumerate(target):
            fields[i, AMINO_ACIDS.index(aa)] = 3.0
        for i in range(5):
            for j in range(i + 1, 5):
                ai = AMINO_ACIDS.index(target[i])
                aj = AMINO_ACIDS.index(target[j])
                couplings[i, j, ai, aj] = 1.5
                couplings[j, i, aj, ai] = 1.5

        cfg = REMCConfig(
            temperatures=(0.1, 0.3, 0.7, 1.5),
            n_greedy=4,
            n_random=4,
            n_steps_stage1=120,
            early_stop_patience=60,
            top_k=5,
            seed=7,
        )
        run1 = design_peptides(fields, couplings, config=cfg)
        run2 = design_peptides(fields, couplings, config=cfg)
        self.assertEqual(run1, run2)
        self.assertEqual(run1[0]["sequence"], target)
        expected_e = potts_energy(target, fields, couplings)["total"]
        self.assertAlmostEqual(run1[0]["energy_nn"], expected_e, places=12)
        self.assertAlmostEqual(run1[0]["energy_full"], expected_e, places=12)

    def test_fixed_positions_and_stage2_physical_refinement(self):
        # Neutral neural landscape so Stage 2 physical potential strictly prefers 'W' at mutable sites.
        fields = np.zeros((4, 20), dtype=np.float64)
        couplings = np.zeros((4, 4, 20, 20), dtype=np.float64)
        fixed = {0: "V", 3: "K"}

        def physical_fn(sequence: str) -> tuple[float, float]:
            w_count = sequence.count("W")
            return (-10.0 * w_count, -5.0 * w_count)

        cfg = REMCConfig(
            temperatures=(0.1, 0.3, 1.0),
            n_greedy=2,
            n_random=2,
            n_steps_stage1=30,
            n_steps_stage2=80,
            wu=0.1,
            top_k=4,
            seed=19,
        )
        results = design_peptides(
            fields,
            couplings,
            fixed_positions=fixed,
            physical_energy_fn=physical_fn,
            config=cfg,
        )
        self.assertGreater(len(results), 0)
        for item in results:
            seq = item["sequence"]
            self.assertEqual(seq[0], "V")
            self.assertEqual(seq[3], "K")
            expected_full = item["energy_nn"] + cfg.wu * (item["energy_stab"] + item["energy_bind"])
            self.assertAlmostEqual(item["energy_full"], expected_full, places=12)
        self.assertEqual(results[0]["sequence"], "VWWK")
        self.assertAlmostEqual(results[0]["energy_full"], -3.0, places=12)

    def test_composite_sequence_and_inverse_energies_and_validation(self):
        h1 = np.zeros((3, 20), dtype=np.float64)
        e1 = np.zeros((3, 3, 20, 20), dtype=np.float64)
        h2 = np.zeros((3, 20), dtype=np.float64)
        e2 = np.zeros((3, 3, 20, 20), dtype=np.float64)
        for idx, aa in enumerate("GIL"):
            h2[idx, AMINO_ACIDS.index(aa)] = 4.0

        cfg = REMCConfig(
            temperatures=(0.1, 0.5),
            n_greedy=2,
            n_random=2,
            n_steps_stage1=80,
            w1=0.5,
            w2=1.0,
            top_k=3,
            seed=11,
        )
        results = design_peptides(h1, e1, inv_fields=h2, inv_couplings=e2, config=cfg)
        self.assertEqual(results[0]["sequence"], "GIL")
        self.assertAlmostEqual(results[0]["energy_nn"], -12.0, places=12)

        with self.assertRaises(ValueError):
            design_peptides(h1, e1, config=cfg)
        with self.assertRaises(ValueError):
            REMCConfig(temperatures=(1.0, 0.1))
        with self.assertRaises(ValueError):
            design_peptides(h1, e1, fixed_positions={9: "A"}, config=REMCConfig(w1=1.0, w2=0.0))


if __name__ == "__main__":
    unittest.main()

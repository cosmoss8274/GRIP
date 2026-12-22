"""Analytical checks for Potts MRF energy, conditional pseudo-likelihood and training."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from grip_models import BaseEnergyModel, load_config, prepare_record
from grip_models.model.heads import (
    LossHead,
    PairHead,
    canonicalize_pair_couplings,
    conditional_pair_logits,
)


class EnergyCalculationTests(unittest.TestCase):
    def setUp(self):
        # 3-site peptide over a 3-symbol alphabet so conditional k not in {i, j} terms are active.
        self.seq = torch.tensor(
            [[[1.0, -0.5, 2.0], [0.3, 1.5, -0.8], [-1.2, 0.4, 0.9]]], dtype=torch.float64
        )
        raw_pair = torch.arange(3 * 3 * 3 * 3, dtype=torch.float64).reshape(1, 3, 3, 3, 3) / 17.0
        self.pair = canonicalize_pair_couplings(raw_pair, 3).reshape(1, 3, 3, 9)
        self.labels = torch.tensor([[0, 1, 2]])

    def score(self, seq=None, pair=None, labels=None):
        return BaseEnergyModel.calculate_energies(
            {
                "seqhead": {"logits": self.seq if seq is None else seq},
                "pairhead": {"logits": self.pair if pair is None else pair},
            },
            {},
            {"aatype": self.labels if labels is None else labels},
        )

    def test_pair_head_enforces_exact_symmetry_and_zero_self_couplings(self):
        head = PairHead(SimpleNamespace(enabled=True), num_in_channel=64).eval()
        reps = {"pair": torch.randn(2, 5, 5, 64)}
        out = head({}, reps, {})["logits"].reshape(2, 5, 5, 21, 21)
        torch.testing.assert_close(out, out.permute(0, 2, 1, 4, 3), rtol=0, atol=1e-6)
        diag = torch.diagonal(out, dim1=1, dim2=2)
        self.assertEqual(diag.abs().max().item(), 0.0)

    def test_potts_energy_matches_explicit_hamiltonian_sum(self):
        x = self.labels[0].tolist()
        h = self.seq[0]
        e = self.pair[0].reshape(3, 3, 3, 3)
        expected_single = -sum(h[i, x[i]].item() for i in range(3))
        expected_pair = -sum(e[i, j, x[i], x[j]].item() for i in range(3) for j in range(i + 1, 3))
        actual = self.score()
        self.assertAlmostEqual(actual["single"].item(), expected_single, places=12)
        self.assertAlmostEqual(actual["pair"].item(), expected_pair, places=12)
        self.assertAlmostEqual(actual["total"].item(), expected_single + expected_pair, places=12)

    def test_conditional_energy_matches_full_potts_energy_difference(self):
        """Boltzmann consistency theorem: Delta E_ij(a, b | x_{\\{i,j\\}}) == Delta E_nn(x')."""
        cond = conditional_pair_logits(self.seq, self.pair, self.labels)  # -E_ij
        base_energy = self.score()["total"].item()
        x = self.labels[0].tolist()
        for i in range(3):
            for j in range(i + 1, 3):
                base_cond_energy = -cond[0, i, j, x[i], x[j]].item()
                for a in range(3):
                    for b in range(3):
                        alt = list(x)
                        alt[i], alt[j] = a, b
                        alt_energy = self.score(labels=torch.tensor([alt]))["total"].item()
                        alt_cond_energy = -cond[0, i, j, a, b].item()
                        self.assertAlmostEqual(
                            alt_energy - base_energy,
                            alt_cond_energy - base_cond_energy,
                            places=12,
                        )

    def test_pairwise_pseudo_likelihood_matches_bruteforce_eqs_4_to_7(self):
        loss = LossHead(SimpleNamespace(l1_weight=0.0, l2_weight=0.0), 1)
        x = self.labels[0].tolist()
        h = self.seq[0]
        e = self.pair[0].reshape(3, 3, 3, 3)

        expected_le = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                neg_energies = []
                for a in range(3):
                    for b in range(3):
                        val = h[i, a].item() + h[j, b].item() + e[i, j, a, b].item()
                        for k in range(3):
                            if k not in (i, j):
                                val += e[i, k, a, x[k]].item() + e[j, k, b, x[k]].item()
                        neg_energies.append(val)
                log_z = math.log(sum(math.exp(v) for v in neg_energies))
                obs_idx = x[i] * 3 + x[j]
                expected_le += log_z - neg_energies[obs_idx]

        actual = loss._compute_pair_loss(self.pair, self.seq, self.labels)
        self.assertAlmostEqual(actual.item(), expected_le, places=12)

        # Batch averaging keeps the loss scale invariant to repeated identical examples.
        batched = loss._compute_pair_loss(
            self.pair.repeat(2, 1, 1, 1),
            self.seq.repeat(2, 1, 1),
            self.labels.repeat(2, 1),
        )
        self.assertAlmostEqual(batched.item(), expected_le, places=12)

    def test_equivalent_head_layouts(self):
        expected = self.score()
        actual = self.score(self.seq.unsqueeze(1), self.pair.reshape(1, 3, 3, 3, 3))
        for key in expected:
            self.assertTrue(torch.equal(expected[key], actual[key]))

    def test_energy_batch_matches_independent_records(self):
        seq = torch.cat([self.seq, self.seq.flip(1)])
        pair = torch.cat([self.pair, self.pair.flip(-1)])
        labels = torch.cat([self.labels, self.labels.flip(1)])
        together = self.score(seq, pair, labels)
        separate = [
            self.score(seq[i : i + 1], pair[i : i + 1], labels[i : i + 1]) for i in range(2)
        ]
        for key in together:
            torch.testing.assert_close(
                together[key],
                torch.cat([item[key] for item in separate]),
                rtol=0,
                atol=1e-12,
            )

    def test_single_site_has_zero_pair_energy_and_zero_pair_loss(self):
        seq, pair, labels = self.seq[:, :1], self.pair[:, :1, :1], self.labels[:, :1]
        energy = self.score(seq, pair, labels)
        self.assertEqual(energy["pair"].item(), 0.0)
        self.assertAlmostEqual(energy["single"].item(), -seq[0, 0, labels[0, 0]].item(), places=12)
        loss = LossHead(SimpleNamespace(l1_weight=0.0, l2_weight=0.0), 1)
        self.assertEqual(loss._compute_pair_loss(pair, seq, labels).item(), 0.0)

    def test_loss_regularizes_both_fields_and_couplings(self):
        loss = LossHead(SimpleNamespace(l1_weight=0.03, l2_weight=0.07), 1)
        seq = self.seq.clone().requires_grad_()
        pair = self.pair.clone().requires_grad_()
        result = loss(
            {"seqhead": {"logits": seq}, "pairhead": {"logits": pair}},
            {},
            {"aatype": self.labels},
        )
        self.assertIn("reg", result)
        self.assertGreater(result["reg"].item(), 0.0)
        result["total"].backward()
        self.assertIsNotNone(seq.grad)
        self.assertIsNotNone(pair.grad)
        self.assertGreater(seq.grad.abs().sum().item(), 0.0)
        self.assertGreater(pair.grad.abs().sum().item(), 0.0)

    def test_invalid_dimensions_raise(self):
        cases = [
            {"seq": torch.zeros(1, 3)},
            {"seq": torch.zeros(1, 3, 3, 3)},
            {"seq": self.seq[:, :1]},
            {"labels": self.labels[:, :1]},
            {"pair": self.pair[..., :5]},
            {"pair": torch.zeros(1, 3, 2, 9)},
            {"pair": torch.zeros(1, 3, 3, 3, 2)},
            {"seq": self.seq[:, :0], "labels": self.labels[:, :0]},
        ]
        for case in cases:
            with self.subTest(case=tuple(case)), self.assertRaises(ValueError):
                self.score(**case)

    def test_missing_heads_and_labels_raise(self):
        for headers, batch in [
            ({}, {"aatype": self.labels}),
            ({"seqhead": {"logits": self.seq}}, {"aatype": self.labels}),
            ({"seqhead": {"logits": self.seq}, "pairhead": {"logits": self.pair}}, {}),
        ]:
            with self.subTest(headers=tuple(headers)), self.assertRaises(KeyError):
                BaseEnergyModel.calculate_energies(headers, {}, batch)

    def test_model_rejects_mixed_peptide_lengths_before_computation(self):
        config = load_config()
        model = BaseEnergyModel(config).eval()
        record = prepare_record({"epitope_sequence": "AAAAAAAA", "mhc": "ACDE"}, config)
        batch = {key: value.repeat(2, *([1] * (value.ndim - 1))) for key, value in record.items()}
        batch["epitope_lengths"] = torch.tensor([8, 7])
        with patch.object(model, "_run_evoformer") as trunk:
            with self.assertRaises(ValueError):
                model(batch, compute_loss=False)
            trunk.assert_not_called()

    def test_inference_does_not_call_training_loss(self):
        config = load_config()
        model = BaseEnergyModel(config).eval()
        batch = prepare_record({"epitope_sequence": "AAAAAAAA", "mhc": "ACDE"}, config)
        with patch.object(
            model.loss_head,
            "forward",
            side_effect=AssertionError("Training loss called"),
        ):
            with torch.inference_mode():
                result = model(batch, compute_loss=False)
        self.assertTrue(torch.isfinite(result["energies"]["total"]).all())

    def test_checkpointed_training_preserves_input_embedding_gradients(self):
        for use_tri_att in (False, True):
            with self.subTest(use_triangle_attention=use_tri_att):
                config = load_config()
                config.model.num_layers = 1
                config.model.use_triangle_attention = use_tri_att
                batch = prepare_record({"epitope_sequence": "ARND", "mhc": "ACDE"}, config)
                grads = []
                for use_checkpoint in (False, True):
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(17)
                        model = BaseEnergyModel(config).train()
                    model.use_checkpoint = use_checkpoint
                    output = model(batch, compute_loss=True, compute_energy=False)
                    output["losses"]["total"].backward()
                    watched = (
                        model.linear_mhc_m.weight.grad,
                        model.linear_single_projection.weight.grad,
                        model.linear_pair_projection.weight.grad,
                    )
                    for tensor in watched:
                        self.assertIsNotNone(tensor)
                        self.assertGreater(tensor.abs().sum().item(), 0.0)
                    grads.append(watched)
                for plain, checkpointed in zip(*grads):
                    torch.testing.assert_close(checkpointed, plain, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

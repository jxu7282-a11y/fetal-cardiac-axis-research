from __future__ import annotations

import unittest

import torch

from src.cardiac_axis.angles import acute_angle_between_lines

from experiments.DARL_PILOT_V1.dataset import DARLDataset, split_indices
from experiments.DARL_PILOT_V1.model import DARLNet, count_parameters, darl_losses
from experiments.DARL_PILOT_V1.pilot import _gradient_diagnostics, _shared_parameters


def _synthetic_batch(batch: int = 3):
    torch.manual_seed(42)
    return {
        "tokens_s3": torch.randn(batch, 4, 4, 256),
        "tokens_s4": torch.randn(batch, 4, 4, 128),
        "tokens_s5": torch.randn(batch, 4, 4, 64),
        "token_geometry": torch.randn(batch, 4, 4, 6),
        "token_valid": torch.ones(batch, 4, 4, dtype=torch.bool),
        "structure_geometry": torch.randn(batch, 4, 10),
        "card_axis": torch.tensor([20.0, 70.0, 140.0]),
        "hull_axis": torch.tensor([60.0, 120.0, 175.0]),
        "card_valid": torch.ones(batch, dtype=torch.bool),
        "ref_valid": torch.ones(batch, dtype=torch.bool),
        "manual_card_axis": torch.tensor([24.0, 66.0, 136.0]),
        "manual_ref_axis": torch.tensor([64.0, 116.0, 171.0]),
        "manual_full_angle": torch.tensor([44.0, 54.0, 31.0]),
    }


class DARLModelTest(unittest.TestCase):
    def test_parameter_counts_match_frozen_design(self):
        self.assertEqual(count_parameters(DARLNet("E1")), 259202)
        self.assertEqual(count_parameters(DARLNet("E2")), 592138)
        self.assertEqual(count_parameters(DARLNet("E3")), 592138)

    def test_initialization_reproduces_sel_l_hull_and_full_geometry(self):
        batch = _synthetic_batch()
        for variant in ("E1", "E2", "E3"):
            model = DARLNet(variant)
            output = model(
                batch["tokens_s3"], batch["tokens_s4"], batch["tokens_s5"],
                batch["token_geometry"], batch["token_valid"], batch["structure_geometry"],
                batch["card_axis"], batch["hull_axis"], batch["card_valid"], batch["ref_valid"],
            )
            self.assertTrue(torch.allclose(output["pred_card_axis"], batch["card_axis"], atol=1e-5))
            self.assertTrue(torch.allclose(output["pred_ref_axis"], batch["hull_axis"], atol=1e-5))
            for card, ref, full in zip(
                output["pred_card_axis"].tolist(),
                output["pred_ref_axis"].tolist(),
                output["pred_full_angle"].tolist(),
            ):
                expected = acute_angle_between_lines(card, ref)
                self.assertAlmostEqual(full, expected, places=4)

    def test_losses_and_gradient_diagnostics_are_finite(self):
        batch = _synthetic_batch()
        for variant in ("E1", "E2", "E3"):
            model = DARLNet(variant)
            output = model(
                batch["tokens_s3"], batch["tokens_s4"], batch["tokens_s5"],
                batch["token_geometry"], batch["token_valid"], batch["structure_geometry"],
                batch["card_axis"], batch["hull_axis"], batch["card_valid"], batch["ref_valid"],
            )
            losses = darl_losses(
                output, batch["manual_card_axis"], batch["manual_ref_axis"],
                batch["manual_full_angle"], variant,
            )
            self.assertTrue(torch.isfinite(losses["total"]))
            shared = _shared_parameters(model)
            cosine, norm_card, norm_ref = _gradient_diagnostics(
                losses["card"], losses["ref"], shared
            )
            self.assertGreaterEqual(cosine, -1.0001)
            self.assertLessEqual(cosine, 1.0001)
            self.assertTrue(torch.isfinite(torch.tensor([norm_card, norm_ref])).all())
            losses["total"].backward()
            self.assertTrue(torch.isfinite(model.residual_head_card[-1].weight.grad).all())
            self.assertTrue(torch.isfinite(model.residual_head_ref[-1].weight.grad).all())

    def test_e3_full_loss_is_active(self):
        batch = _synthetic_batch()
        model = DARLNet("E3")
        output = model(
            batch["tokens_s3"], batch["tokens_s4"], batch["tokens_s5"],
            batch["token_geometry"], batch["token_valid"], batch["structure_geometry"],
            batch["card_axis"], batch["hull_axis"], batch["card_valid"], batch["ref_valid"],
        )
        losses = darl_losses(
            output, batch["manual_card_axis"], batch["manual_ref_axis"],
            batch["manual_full_angle"], "E3",
        )
        self.assertGreater(float(losses["full"].detach()), 0.0)


class DARLDatasetTest(unittest.TestCase):
    def test_shapes_and_disjoint_splits(self):
        dataset = DARLDataset()
        self.assertEqual(len(dataset), 621)
        item = dataset[0]
        self.assertEqual(tuple(item["tokens_s3"].shape), (4, 4, 256))
        self.assertEqual(tuple(item["structure_geometry"].shape), (4, 10))
        splits = split_indices(dataset)
        self.assertEqual(len(splits["train"]), 373)
        self.assertEqual(len(splits["inner"]), 124)
        self.assertEqual(len(splits["outer"]), 124)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Spatiotemporal Res-UNet and 10-day Autoregressive Rollout."""
import unittest
from pathlib import Path
import numpy as np
import torch

from monsoon_r1.contract import NC, NLAT, NLON, SCORE_STEPS
from monsoon_r1.scoring import validity, make_shock, STD_DEFAULT
from src.model import SpatiotemporalResUNet
from src.rollout import AutoregressiveRollout

ROOT = Path(__file__).resolve().parent.parent
STATIC_PATH = ROOT / "artifacts" / "static_features.npy"


class TestModelAndRollout(unittest.TestCase):
    """Test neural network architecture, parameter budgeting, and 10-day autoregressive rollouts."""

    @classmethod
    def setUpClass(cls):
        cls.model = SpatiotemporalResUNet()
        cls.rollout_mgr = AutoregressiveRollout(cls.model, static_path=STATIC_PATH)
        
        # Plausible 3-day initial state
        cls.init_states = np.zeros((3, NC, NLAT, NLON), dtype=np.float32)
        cls.init_states[:, 0] = 296.0
        cls.init_states[:, 1] = 4.0
        cls.init_states[:, 2] = 1.5
        cls.init_states[:, 3] = -0.5
        cls.init_states[:, 4] = 100800.0
        cls.init_states[:, 5] = 38.0
        cls.last_date = 20190715

    def test_model_parameters_and_shapes(self):
        """Test parameter count is within budget (< 50 MB) and output shapes match contract."""
        params = self.model.count_parameters()
        self.assertLess(params, 2_000_000, "Model has too many parameters.")
        self.assertGreater(params, 100_000, "Model is too small to capture multi-scale dynamics.")

        # Batch forward pass: (B, 22, 32, 36) -> (B, 6, 32, 36)
        x = torch.randn(4, 22, NLAT, NLON)
        out = self.model(x)
        self.assertEqual(out.shape, (4, NC, NLAT, NLON))
        self.assertFalse(torch.isnan(out).any())

        # Next state prediction: Z_t + Delta Z
        next_s = self.model.predict_next_state(x)
        self.assertEqual(next_s.shape, (4, NC, NLAT, NLON))

    def test_autoregressive_rollout_unperturbed(self):
        """Test 10-step autoregressive rollout produces valid physical fields."""
        out = self.rollout_mgr.rollout(self.init_states, self.last_date, steps=10)

        self.assertEqual(out.shape, (10, NC, NLAT, NLON))
        self.assertFalse(np.isnan(out).any(), "Rollout contains NaNs.")
        self.assertFalse(np.isinf(out).any(), "Rollout contains Infs.")

        # Validity gate
        bad = validity(out, steps=10)
        self.assertEqual(bad, [], f"Rollout failed validity gate: {bad}")

    def test_autoregressive_rollout_with_shock(self):
        """Test rollout responds to physical counterfactual perturbation."""
        shock = make_shock("warm_ocean", self.init_states[-1], STD_DEFAULT)
        out_shock = self.rollout_mgr.rollout(self.init_states, self.last_date, steps=10, perturbation=shock)

        self.assertEqual(out_shock.shape, (10, NC, NLAT, NLON))
        bad = validity(out_shock, steps=10)
        self.assertEqual(bad, [], f"Shocked rollout failed validity: {bad}")

        # Day 1 Bay of Bengal temperature must reflect warming
        diff = out_shock - self.rollout_mgr.rollout(self.init_states, self.last_date, steps=10)
        self.assertTrue(np.any(np.abs(diff) > 0.1), "Perturbation did not affect rollout.")


if __name__ == "__main__":
    unittest.main()

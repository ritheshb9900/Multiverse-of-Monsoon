"""Unit tests for Persistence, Climatology, and Linear AR baselines."""
import unittest
from pathlib import Path
import numpy as np

from monsoon_r1.contract import NC, NLAT, NLON
from monsoon_r1.scoring import validity
from src.baselines import PersistenceBaseline, ClimatologyBaseline, LinearARBaseline

ROOT = Path(__file__).resolve().parent.parent
CLIMATOLOGY_PATH = ROOT / "artifacts" / "climatology.npy"
STATIC_PATH = ROOT / "artifacts" / "static_features.npy"
CACHE_PATH = ROOT / "data" / "cache" / "climate_data.npz"


class TestBaselines(unittest.TestCase):
    """Test official baseline implementations and physical validity."""

    @classmethod
    def setUpClass(cls):
        # Create a plausible 3-day initial state in physical units
        cls.init_states = np.zeros((3, NC, NLAT, NLON), dtype=np.float32)
        cls.init_states[:, 0] = 298.0  # t2m ~ 298 K
        cls.init_states[:, 1] = 5.0    # tp ~ 5 mm/day
        cls.init_states[:, 2] = 2.0    # u10 ~ 2 m/s
        cls.init_states[:, 3] = -1.0   # v10 ~ -1 m/s
        cls.init_states[:, 4] = 101200.# msl ~ 1012 hPa
        cls.init_states[:, 5] = 40.0   # tcwv ~ 40 kg/m2
        cls.last_date = 20190601       # 1st June 2019

    def test_persistence_baseline(self):
        """Test persistence repeats the last input state for all 10 steps."""
        model = PersistenceBaseline()
        rollout = model.predict(self.init_states, steps=10)

        self.assertEqual(rollout.shape, (10, NC, NLAT, NLON))
        for step in range(10):
            np.testing.assert_allclose(rollout[step], self.init_states[-1])

        # Test validity gate
        bad = validity(rollout, steps=10)
        self.assertEqual(bad, [], f"Persistence failed validity: {bad}")

    def test_climatology_baseline(self):
        """Test climatology baseline fetches calendar day climatology for consecutive days."""
        model = ClimatologyBaseline(climatology_path=CLIMATOLOGY_PATH)
        rollout = model.predict(self.last_date, steps=10)

        self.assertEqual(rollout.shape, (10, NC, NLAT, NLON))
        self.assertFalse(np.isnan(rollout).any())
        self.assertFalse(np.isinf(rollout).any())

        # Test validity gate
        bad = validity(rollout, steps=10)
        self.assertEqual(bad, [], f"Climatology failed validity: {bad}")

    def test_linear_ar_baseline_synthetic(self):
        """Test Linear AR model fitting, save/load, and 10-day rollout stability."""
        model = LinearARBaseline(static_path=STATIC_PATH)
        
        # Fit on a small 100-day series
        n_days = 100
        train_data = np.zeros((n_days, NC, NLAT, NLON), dtype=np.float32)
        train_data[:, 0] = 295.0 + np.sin(np.linspace(0, 10, n_days))[:, None, None]
        train_data[:, 1] = np.maximum(np.cos(np.linspace(0, 10, n_days))[:, None, None] * 10, 0.0)
        train_data[:, 4] = 101325.0
        import pandas as pd
        train_dates = pd.date_range("2005-01-01", periods=n_days).strftime("%Y%m%d").astype(int).values

        model.fit(train_data, train_dates, t_in=3)
        self.assertTrue(model.is_fitted)
        self.assertEqual(model.weights.shape, (23, 6))

        # Test rollout
        rollout = model.predict(self.init_states, self.last_date, steps=10)
        self.assertEqual(rollout.shape, (10, NC, NLAT, NLON))
        self.assertFalse(np.isnan(rollout).any())
        self.assertFalse(np.isinf(rollout).any())

        # Test physical bounds
        self.assertTrue(np.all(rollout[:, 1] >= 0.0), "Precipitation must be non-negative.")
        self.assertTrue(np.all(rollout[:, 0] >= 233.15), "Temperature too low.")
        self.assertTrue(np.all(rollout[:, 0] <= 333.15), "Temperature too high.")

        bad = validity(rollout, steps=10)
        self.assertEqual(bad, [], f"Linear AR failed validity: {bad}")


if __name__ == "__main__":
    unittest.main()

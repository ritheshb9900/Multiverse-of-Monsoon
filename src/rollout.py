"""Autoregressive 10-day forward rollout engine with physical unit handling.

Features:
- Multi-step iterative state recurrent rollout.
- Dynamic Day-of-Year cyclical embedding updates.
- Supports physical perturbations (counterfactual shocks) on Day t.
- Physical boundary enforcement at inference boundary:
  * Non-negative precipitation (tp >= 0.0 mm/day)
  * Valid temperature range (233.15 - 333.15 K)
  * NaN / Inf detection and prevention
"""
from __future__ import annotations
import datetime as dt
from pathlib import Path
from typing import Optional, Union
import numpy as np
import torch

from monsoon_r1.contract import CHANNELS, NC, NLAT, NLON, T_IN, SCORE_STEPS, doy_sincos
from src.normalization import ChannelNormalizer

ROOT = Path(__file__).resolve().parent.parent
STATIC_PATH = ROOT / "artifacts" / "static_features.npy"
STATS_PATH = ROOT / "stats.json"


def _advance_date(date_int: int, days: int = 1) -> int:
    """Advance YYYYMMDD integer by specified days."""
    s = str(int(date_int))
    d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=days)
    return int(d.strftime("%Y%m%d"))


def _doy_from_int(date_int: int) -> int:
    """Extract day-of-year (1-366) from YYYYMMDD integer."""
    s = str(int(date_int))
    d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
    return d.timetuple().tm_yday


class AutoregressiveRollout:
    """Autoregressive rollout manager for Spatiotemporal Res-UNet."""

    def __init__(
        self,
        model: torch.nn.Module,
        normalizer: Optional[ChannelNormalizer] = None,
        static_path: Union[str, Path] = STATIC_PATH,
        device: Union[str, torch.device] = "cpu",
    ):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

        self.normalizer = normalizer or ChannelNormalizer(STATS_PATH)

        # Load and scale static features
        static_path = Path(static_path).resolve()
        static_np = np.load(static_path).astype(np.float32)  # (2, 32, 36)
        static_norm = static_np.copy()
        static_norm[1] = static_norm[1] / 1000.0  # elevation in km
        self.static_tensor = torch.from_numpy(static_norm).unsqueeze(0).to(self.device)  # (1, 2, 32, 36)

    @torch.no_grad()
    def rollout(
        self,
        init_states: np.ndarray,
        last_date: int,
        steps: int = SCORE_STEPS,
        perturbation: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run an autoregressive rollout.
        
        Args:
            init_states: (3, 6, 32, 36) physical units [t-2, t-1, t].
            last_date: YYYYMMDD integer for Day t.
            steps: Number of forward forecast steps (default 10).
            perturbation: Optional (6, 32, 36) physical delta added to Day t.
            
        Returns:
            rollout_phys: (steps, 6, 32, 36) float32 in physical units.
        """
        states = init_states.copy()  # (3, 6, 32, 36)
        if perturbation is not None:
            # Physical shock applied to the latest input day before rollout
            states[-1] = states[-1] + perturbation

        # Normalize 3-day history: (3, 6, 32, 36)
        z_norm = self.normalizer.normalize(states, channel_axis=1)  # (3, 6, 32, 36)
        z_tensor = torch.from_numpy(z_norm).to(self.device)  # (3, 6, 32, 36)

        # Maintain 3-day sliding history of normalized states
        history = [z_tensor[0:1], z_tensor[1:2], z_tensor[2:3]]  # each (1, 6, 32, 36)

        curr_date = last_date
        pred_z_list = []

        for step in range(steps):
            # 1. Day-of-year embedding for Day t of current step
            doy = _doy_from_int(curr_date)
            doy_pair = torch.tensor(doy_sincos(doy), dtype=torch.float32, device=self.device)  # (2,)
            doy_spatial = doy_pair.view(1, 2, 1, 1).expand(1, 2, NLAT, NLON)  # (1, 2, 32, 36)

            # 2. Assemble 22-channel input: (1, 18, 32, 36) + (1, 2, 32, 36) + (1, 2, 32, 36)
            hist_18 = torch.cat(history, dim=1)  # (1, 18, 32, 36)
            x_22 = torch.cat([hist_18, self.static_tensor, doy_spatial], dim=1)  # (1, 22, 32, 36)

            # 3. Model forward pass: predicts residual tendency Delta Z_{t+1}
            delta_z = self.model(x_22)  # (1, 6, 32, 36)

            # 4. Next state: Z_{t+1} = Z_t + Delta Z_{t+1}
            next_z = history[-1] + delta_z  # (1, 6, 32, 36)
            pred_z_list.append(next_z.squeeze(0).cpu().numpy())

            # 5. Advance history window
            history.pop(0)
            history.append(next_z)
            curr_date = _advance_date(curr_date, 1)

        # 6. Stack normalized predictions: (steps, 6, 32, 36)
        rollout_z = np.stack(pred_z_list, axis=0).astype(np.float32)

        # 7. Denormalize to physical units with physical clamping
        rollout_phys = self.normalizer.denormalize(rollout_z, channel_axis=1, clamp_physical=True)

        return rollout_phys.astype(np.float32)

"""Official baseline forecasting models for Monsoon Track 2.

Implements:
1. PersistenceBaseline: repeats Day t physical state for all forward lead steps.
2. ClimatologyBaseline: calendar-day circular smoothed climatology for Day t+1..t+10.
3. LinearARBaseline: multi-channel linear autoregressive model trained with ridge regularization.
"""
from __future__ import annotations
import datetime as dt
from pathlib import Path
from typing import Optional, Union
import numpy as np

from monsoon_r1.contract import CHANNELS, NC, NLAT, NLON, doy_sincos
from monsoon_r1.stats import _doy_index
from src.normalization import ChannelNormalizer

ROOT = Path(__file__).resolve().parent.parent
CLIMATOLOGY_PATH = ROOT / "artifacts" / "climatology.npy"
STATIC_PATH = ROOT / "artifacts" / "static_features.npy"
STATS_PATH = ROOT / "stats.json"


def _advance_date(date_int: int, days: int = 1) -> int:
    """Advance YYYYMMDD integer by specified days."""
    s = str(int(date_int))
    d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=days)
    return int(d.strftime("%Y%m%d"))


class PersistenceBaseline:
    """Persistence forecasting baseline.
    
    Predicts X_{t+k} = X_t for all lead steps k in physical units.
    """

    def __init__(self):
        self.name = "Persistence"

    def predict(self, init_states: np.ndarray, steps: int = 10) -> np.ndarray:
        """Forecast forward steps.
        
        Args:
            init_states: (3, 6, 32, 36) or (B, 3, 6, 32, 36) physical units.
            steps: Number of forward forecast days (default 10).
            
        Returns:
            rollout: (steps, 6, 32, 36) or (B, steps, 6, 32, 36) physical units.
        """
        if init_states.ndim == 4:
            # (3, 6, 32, 36) -> repeat last day: shape (steps, 6, 32, 36)
            last = init_states[-1]  # (6, 32, 36)
            return np.repeat(last[None, ...], steps, axis=0).astype(np.float32)
        elif init_states.ndim == 5:
            # (B, 3, 6, 32, 36) -> shape (B, steps, 6, 32, 36)
            last = init_states[:, -1]  # (B, 6, 32, 36)
            return np.repeat(last[:, None, ...], steps, axis=1).astype(np.float32)
        else:
            raise ValueError(f"Expected 4D or 5D array, got ndim={init_states.ndim}")


class ClimatologyBaseline:
    """15-day circular smoothed climatology baseline.
    
    Fetches the calendar-day climatological mean field from artifacts/climatology.npy
    for each target forecast day t+1..t+steps.
    """

    def __init__(self, climatology_path: Union[str, Path] = CLIMATOLOGY_PATH):
        climatology_path = Path(climatology_path).resolve()
        if not climatology_path.is_file():
            raise FileNotFoundError(f"Climatology artifact not found: {climatology_path}")
        self.climatology = np.load(climatology_path).astype(np.float32)  # (366, 6, 32, 36)
        self.name = "Climatology"

    def predict(self, last_date: int, steps: int = 10) -> np.ndarray:
        """Forecast forward steps given the date of init_states[-1] (Day t).
        
        Args:
            last_date: YYYYMMDD integer of Day t.
            steps: Number of forward forecast days (default 10).
            
        Returns:
            rollout: (steps, 6, 32, 36) in physical units.
        """
        s = str(int(last_date))
        curr_d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
        
        out = np.zeros((steps, NC, NLAT, NLON), dtype=np.float32)
        for k in range(steps):
            target_d = curr_d + dt.timedelta(days=k + 1)
            idx = _doy_index(target_d)
            out[k] = self.climatology[idx]
            
        return out


class LinearARBaseline:
    """Linear Autoregressive (AR) baseline with Ridge regularization.
    
    Learns linear mapping W, b from normalized 22-channel input (18 dynamic + 2 static + 2 doy)
    to predict next-day normalized residual tendency Delta Z_{t+1} = Z_{t+1} - Z_t.
    Performs 10-day autoregressive unrolling with dynamic state recurrence.
    """

    def __init__(
        self,
        normalizer: Optional[ChannelNormalizer] = None,
        static_path: Union[str, Path] = STATIC_PATH,
        alpha: float = 1e-2,
    ):
        self.name = "LinearAR"
        self.normalizer = normalizer or ChannelNormalizer(STATS_PATH)
        self.alpha = alpha  # Ridge penalty
        
        static_path = Path(static_path).resolve()
        static = np.load(static_path).astype(np.float32)  # (2, 32, 36)
        # static features normalized: lsm in [0, 1], orography / 1000 in km
        self.static_features = static.copy()
        self.static_features[1] = self.static_features[1] / 1000.0
        
        self.weights: Optional[np.ndarray] = None  # (23, 6) including bias row
        self.is_fitted = False

    def fit(self, train_data: np.ndarray, train_dates: np.ndarray, t_in: int = 3):
        """Fit Ridge regression on normalized training split observations.
        
        Args:
            train_data: (N, 6, 32, 36) physical units.
            train_dates: (N,) int YYYYMMDD.
        """
        # Normalize dynamic data
        z_data = self.normalizer.normalize(train_data, channel_axis=1)  # (N, 6, 32, 36)
        n_samples = len(train_dates) - t_in
        if n_samples <= 0:
            raise ValueError(f"Insufficient training samples: {n_samples}")

        # Compute DOY sin/cos
        doys = [dt.date(int(str(d)[:4]), int(str(d)[4:6]), int(str(d)[6:])).timetuple().tm_yday for d in train_dates]
        doy_sc = np.array([doy_sincos(d) for d in doys], dtype=np.float32)  # (N, 2)

        # Accumulate sufficient statistics X^T X and X^T Y over time
        # Features per grid cell: 18 dynamic + 2 static + 2 doy + 1 bias = 23 features
        # Target: Delta Z = Z_{t+1} - Z_t (6 channels)
        n_feat = t_in * NC + 2 + 2 + 1  # 23
        xtx = np.zeros((n_feat, n_feat), dtype=np.float64)
        xty = np.zeros((n_feat, NC), dtype=np.float64)

        # Static features reshaped: (2, 32*36)
        stat_flat = self.static_features.reshape(2, -1)  # (2, 1152)

        # Process in chunks of 500 samples to keep memory minimal
        chunk_size = 500
        for start_i in range(0, n_samples, chunk_size):
            end_i = min(start_i + chunk_size, n_samples)
            m = end_i - start_i
            
            # Extract inputs: (m, 18, 32, 36)
            hist_stack = np.stack([z_data[i : i + t_in].reshape(t_in * NC, NLAT, NLON) for i in range(start_i, end_i)], axis=0) # (m, 18, 32, 36)
            hist_flat = hist_stack.reshape(m, t_in * NC, -1)  # (m, 18, 1152)
            
            # Static broadcast: (m, 2, 1152)
            stat_bc = np.broadcast_to(stat_flat[None, :, :], (m, 2, NLAT * NLON))
            
            # DOY broadcast for last input day (i + t_in - 1): (m, 2, 1152)
            doy_pairs = doy_sc[start_i + t_in - 1 : end_i + t_in - 1]  # (m, 2)
            doy_bc = np.broadcast_to(doy_pairs[:, :, None], (m, 2, NLAT * NLON))
            
            # Bias row: (m, 1, 1152)
            bias_bc = np.ones((m, 1, NLAT * NLON), dtype=np.float32)
            
            # Concatenate all features: (m, 23, 1152) -> transpose to (m * 1152, 23)
            x_chunk = np.concatenate([hist_flat, stat_bc, doy_bc, bias_bc], axis=1) # (m, 23, 1152)
            x_chunk = np.transpose(x_chunk, (0, 2, 1)).reshape(-1, n_feat).astype(np.float64) # (m * 1152, 23)
            
            # Targets: residual Delta Z = Z_{t+1} - Z_t
            target_stack = z_data[start_i + t_in : end_i + t_in]  # (m, 6, 32, 36)
            last_input = z_data[start_i + t_in - 1 : end_i + t_in - 1]  # (m, 6, 32, 36)
            delta_target = (target_stack - last_input).reshape(m, NC, -1)  # (m, 6, 1152)
            y_chunk = np.transpose(delta_target, (0, 2, 1)).reshape(-1, NC).astype(np.float64)  # (m * 1152, 6)
            
            xtx += x_chunk.T @ x_chunk
            xty += x_chunk.T @ y_chunk

        # Solve Ridge regression: W = (X^T X + alpha * I)^{-1} X^T Y
        reg = self.alpha * np.eye(n_feat, dtype=np.float64)
        reg[-1, -1] = 0.0  # Do not penalize bias
        self.weights = np.linalg.solve(xtx + reg, xty).astype(np.float32)  # (23, 6)
        self.is_fitted = True

    def save(self, path: Union[str, Path]):
        """Save fitted weights to npz file."""
        if not self.is_fitted or self.weights is None:
            raise ValueError("Model is not fitted.")
        np.savez(path, weights=self.weights, alpha=self.alpha)

    def load(self, path: Union[str, Path]):
        """Load fitted weights from npz file."""
        z = np.load(path)
        self.weights = z["weights"].astype(np.float32)
        self.alpha = float(z["alpha"])
        self.is_fitted = True

    def predict(self, init_states: np.ndarray, last_date: int, steps: int = 10) -> np.ndarray:
        """Autoregressive 10-day forward rollout.
        
        Args:
            init_states: (3, 6, 32, 36) physical units.
            last_date: YYYYMMDD integer of Day t.
            steps: Number of forecast days (10).
            
        Returns:
            rollout: (steps, 6, 32, 36) physical units.
        """
        if not self.is_fitted or self.weights is None:
            raise RuntimeError("LinearARBaseline must be fitted or loaded before predict.")

        # Normalize 3-day history: (3, 6, 32, 36) -> channel axis is 1
        z_curr = self.normalizer.normalize(init_states, channel_axis=1)  # (3, 6, 32, 36)
        # Decompose weights: dynamic + static + doy features (22, 6) and bias (6,)
        w_feat = self.weights[:22]  # (22, 6)
        w_bias = self.weights[22]   # (6,)

        stat = self.static_features  # (2, 32, 36)
        curr_d = dt.date(int(str(last_date)[:4]), int(str(last_date)[4:6]), int(str(last_date)[6:]))

        rollout_z = np.zeros((steps, NC, NLAT, NLON), dtype=np.float32)
        history_window = [z_curr[0], z_curr[1], z_curr[2]]  # list of 3 arrays of (6, 32, 36)

        for step in range(steps):
            # Day t of this step
            step_d = curr_d + dt.timedelta(days=step)
            step_doy = step_d.timetuple().tm_yday
            doy_pair = np.array(doy_sincos(step_doy), dtype=np.float32)  # (2,)
            doy_spatial = np.broadcast_to(doy_pair[:, None, None], (2, NLAT, NLON))

            # Assemble 22-channel input: (18 dynamic, 2 static, 2 doy)
            hist_18 = np.concatenate(history_window, axis=0)  # (18, 32, 36)
            inp_22 = np.concatenate([hist_18, stat, doy_spatial], axis=0)  # (22, 32, 36)

            # Predict residual Delta Z: (32, 36, 22) @ (22, 6) + bias -> (32, 36, 6)
            inp_trans = np.transpose(inp_22, (1, 2, 0))  # (32, 36, 22)
            delta_z = inp_trans @ w_feat + w_bias  # (32, 36, 6)
            delta_z = np.transpose(delta_z, (2, 0, 1))  # (6, 32, 36)

            # Next state: Z_{t+1} = Z_t + Delta Z
            next_z = history_window[-1] + delta_z
            rollout_z[step] = next_z

            # Shift history window
            history_window.pop(0)
            history_window.append(next_z)

        # Denormalize to physical units with physical clamping
        rollout_phys = self.normalizer.denormalize(rollout_z, channel_axis=1, clamp_physical=True)
        return rollout_phys.astype(np.float32)

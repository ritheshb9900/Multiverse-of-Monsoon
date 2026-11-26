"""Comprehensive evaluation of Persistence, Climatology, and Linear AR baselines.

Evaluates 10-day forward forecasts across real observations on:
- Validation Split (2019-2020)
- Test Split (2021)

Computes official competition metrics:
- Latitude-weighted RMSE (per channel and overall)
- Lead-day breakdown (Day 1, Day 4, Day 8, Day 10)
- Heavy-rain CSI at 10 mm/day
- Skill Score vs better of persistence/climatology
- Anti-blur variance ratio at Day 8
- Validity gate (zero NaNs, non-negative rain, valid temperature)
- Latency and memory consumption
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import time
import numpy as np

from monsoon_r1.contract import CHANNELS, NC, NLAT, NLON, T_IN, SCORE_STEPS
from monsoon_r1 import scoring as S
from src.baselines import PersistenceBaseline, ClimatologyBaseline, LinearARBaseline
from src.normalization import ChannelNormalizer
CACHE_FILE = ROOT / "data" / "cache" / "climate_data.npz"
ARTIFACTS_DIR = ROOT / "artifacts"
WEIGHTS_FILE = ARTIFACTS_DIR / "linear_ar_weights.npz"
METRICS_OUT = ARTIFACTS_DIR / "baseline_metrics.json"

SPLITS = {
    "train": (20050101, 20181231),
    "val": (20190101, 20201231),
    "test": (20210101, 20211231),
}


def load_split_data(split_name: str, cache_path: Path = CACHE_FILE):
    """Load data and dates for a specific split."""
    z = np.load(cache_path)
    all_data = z["data"]
    all_dates = z["dates"]
    
    start_d, end_d = SPLITS[split_name]
    mask = (all_dates >= start_d) & (all_dates <= end_d)
    return all_data[mask], all_dates[mask]


def extract_windows(data: np.ndarray, dates: np.ndarray, t_in: int = 3, steps: int = 10, stride: int = 1):
    """Extract consecutive (init_states, target_rollout, last_date) evaluation windows."""
    window_len = t_in + steps
    n_windows = len(dates) - window_len + 1
    
    inits = []
    targets = []
    last_dates = []
    
    for i in range(0, n_windows, stride):
        init = data[i : i + t_in]             # (3, 6, 32, 36)
        target = data[i + t_in : i + t_in + steps]  # (10, 6, 32, 36)
        last_d = dates[i + t_in - 1]         # Day t date
        
        inits.append(init)
        targets.append(target)
        last_dates.append(last_d)
        
    return inits, targets, last_dates


def evaluate_model_on_windows(model, inits, targets, last_dates, model_type: str, steps: int = 10):
    """Run model on all evaluation windows and compute official metrics."""
    n_windows = len(inits)
    all_preds = []
    latencies_ms = []
    validity_errors = []
    
    t_start = time.perf_counter()
    for i in range(n_windows):
        init = inits[i]
        ld = last_dates[i]
        
        t0 = time.perf_counter()
        if model_type == "persistence":
            pred = model.predict(init, steps=steps)
        elif model_type == "climatology":
            pred = model.predict(ld, steps=steps)
        elif model_type == "linear_ar":
            pred = model.predict(init, ld, steps=steps)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        
        # Check validity
        bad = S.validity(pred, steps=steps)
        if bad:
            validity_errors.extend(bad)
            
        all_preds.append(pred)
        
    total_time_s = time.perf_counter() - t_start
    preds_arr = np.stack(all_preds, axis=0)  # (N, steps, 6, 32, 36)
    targets_arr = np.stack(targets, axis=0)  # (N, steps, 6, 32, 36)
    
    # 1. Overall latitude-weighted RMSE across all windows and steps: per channel (6,)
    channel_rmse = S.rmse_lat(preds_arr, targets_arr)  # (6,)
    mean_rmse = float(channel_rmse.mean())
    
    # 2. Lead-day RMSE breakdown: Day 1 (index 0), Day 4 (index 3), Day 8 (index 7), Day 10 (index 9)
    lead_rmse = {}
    for lead_day in [1, 4, 8, 10]:
        idx = lead_day - 1
        lead_rmse[f"day_{lead_day}"] = {
            "mean": float(S.rmse_lat(preds_arr[:, idx], targets_arr[:, idx]).mean()),
            "by_channel": {CHANNELS[c]: float(S.rmse_lat(preds_arr[:, idx], targets_arr[:, idx])[c]) for c in range(NC)},
        }
        
    # 3. Heavy-rain CSI at 10 mm/day across all predictions
    pred_tp = preds_arr[:, :, 1]  # (N, steps, 32, 36)
    true_tp = targets_arr[:, :, 1]
    rain_csi = S.csi(pred_tp, true_tp, thr=S.RAIN_THRESH)
    
    # 4. Spatial variance ratio at Day 8 (anti-blur test)
    var_ratios = []
    for i in range(n_windows):
        vr = S.variance_ratio(preds_arr[i, 7], targets_arr[i, 7])
        var_ratios.append(vr)
    var_ratios = np.stack(var_ratios, axis=0)  # (N, 6)
    anti_blur_pts = S.anti_blur_points(var_ratios, max_pts=10.0)
    mean_var_ratio = {CHANNELS[c]: float(np.nanmean(var_ratios[:, c])) for c in range(NC)}
    
    return {
        "model_name": model.name,
        "n_windows": n_windows,
        "total_eval_time_s": total_time_s,
        "latency_ms_per_rollout": {
            "mean": float(np.mean(latencies_ms)),
            "p50": float(np.percentile(latencies_ms, 50)),
            "p95": float(np.percentile(latencies_ms, 95)),
            "max": float(np.max(latencies_ms)),
        },
        "validity_errors": validity_errors,
        "overall_rmse": mean_rmse,
        "channel_rmse": {CHANNELS[c]: float(channel_rmse[c]) for c in range(NC)},
        "lead_day_rmse": lead_rmse,
        "heavy_rain_csi": float(rain_csi),
        "day8_anti_blur_points": float(anti_blur_pts),
        "day8_mean_var_ratio": mean_var_ratio,
        "preds_arr": preds_arr,  # Keep for relative skill scoring
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline models on real dataset splits.")
    parser.add_argument("--cache", default=str(CACHE_FILE), help="Path to cached dataset npz")
    parser.add_argument("--artifacts", default=str(ARTIFACTS_DIR), help="Path to artifacts directory")
    parser.add_argument("--stride", type=int, default=1, help="Evaluation window stride in days")
    args = parser.parse_args()

    print("=" * 80)
    print("PHASE 3: BASELINE FORECASTING MODELS EVALUATION")
    print("=" * 80)

    # 1. Load splits
    print("\n1. Loading dataset splits from cache...")
    train_data, train_dates = load_split_data("train", Path(args.cache))
    val_data, val_dates = load_split_data("val", Path(args.cache))
    test_data, test_dates = load_split_data("test", Path(args.cache))
    print(f"  Train split: {len(train_dates)} days ({train_dates[0]} to {train_dates[-1]})")
    print(f"  Val split:   {len(val_dates)} days ({val_dates[0]} to {val_dates[-1]})")
    print(f"  Test split:  {len(test_dates)} days ({test_dates[0]} to {test_dates[-1]})")

    # 2. Instantiate and fit baselines
    print("\n2. Initializing models...")
    normalizer = ChannelNormalizer()
    persistence = PersistenceBaseline()
    climatology = ClimatologyBaseline(Path(args.artifacts) / "climatology.npy")
    linear_ar = LinearARBaseline(normalizer=normalizer, static_path=Path(args.artifacts) / "static_features.npy")

    print("  Fitting Linear AR model on Train split (2005-2018, 5110 samples)...")
    t0_fit = time.perf_counter()
    linear_ar.fit(train_data, train_dates, t_in=3)
    fit_duration = time.perf_counter() - t0_fit
    print(f"  Linear AR fitted in {fit_duration:.2f}s. Saving weights to {WEIGHTS_FILE}...")
    linear_ar.save(WEIGHTS_FILE)

    # 3. Extract evaluation windows
    print(f"\n3. Extracting 10-day evaluation windows (stride={args.stride})...")
    val_inits, val_targets, val_last_dates = extract_windows(val_data, val_dates, stride=args.stride)
    test_inits, test_targets, test_last_dates = extract_windows(test_data, test_dates, stride=args.stride)
    print(f"  Validation windows: {len(val_inits)}")
    print(f"  Test windows:       {len(test_inits)}")

    # 4. Evaluate all baselines on Validation and Test
    all_results = {}
    
    for split_name, inits, targets, last_dates in [
        ("val", val_inits, val_targets, val_last_dates),
        ("test", test_inits, test_targets, test_last_dates),
    ]:
        print(f"\n--- Evaluating on {split_name.upper()} split ({len(inits)} windows) ---")
        split_res = {}
        
        # A. Persistence
        print("  Evaluating Persistence Baseline...")
        res_p = evaluate_model_on_windows(persistence, inits, targets, last_dates, "persistence")
        split_res["persistence"] = res_p
        
        # B. Climatology
        print("  Evaluating Climatology Baseline...")
        res_c = evaluate_model_on_windows(climatology, inits, targets, last_dates, "climatology")
        split_res["climatology"] = res_c
        
        # C. Linear AR
        print("  Evaluating Linear AR Baseline...")
        res_l = evaluate_model_on_windows(linear_ar, inits, targets, last_dates, "linear_ar")
        split_res["linear_ar"] = res_l
        
        # D. Compute relative skill score of Linear AR vs best reference
        targets_arr = np.stack(targets, axis=0)
        skill_dict = S.skill_vs_best_ref(
            res_l["preds_arr"],
            targets_arr,
            res_p["preds_arr"],
            res_c["preds_arr"],
        )
        split_res["linear_ar"]["skill_score_vs_best_ref"] = {
            CHANNELS[c]: float(skill_dict["ss"][c]) for c in range(NC)
        }
        split_res["linear_ar"]["mean_skill_score"] = float(np.nanmean(skill_dict["ss"]))
        
        # CSI skill
        csi_p = res_p["heavy_rain_csi"]
        csi_c = res_c["heavy_rain_csi"]
        csi_l = res_l["heavy_rain_csi"]
        split_res["linear_ar"]["csi_skill"] = float(S.csi_skill(csi_l, csi_p, csi_c))
        
        # Strip large raw prediction arrays before saving JSON
        for k in ["persistence", "climatology", "linear_ar"]:
            del split_res[k]["preds_arr"]
            
        all_results[split_name] = split_res

    # 5. Save machine-readable results
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved baseline evaluation results to: {METRICS_OUT}")

    # 6. Display Comparison Tables
    for split_name in ["val", "test"]:
        sr = all_results[split_name]
        print("\n" + "=" * 90)
        print(f"BASELINE BENCHMARK RESULTS: {split_name.upper()} SET ({sr['persistence']['n_windows']} Windows)")
        print("=" * 90)
        print(f"{'Metric / Model':<28} | {'Persistence':<18} | {'Climatology':<18} | {'Linear AR':<18}")
        print("-" * 90)
        print(f"{'Overall Mean RMSE':<28} | {sr['persistence']['overall_rmse']:<18.4f} | {sr['climatology']['overall_rmse']:<18.4f} | {sr['linear_ar']['overall_rmse']:<18.4f}")
        print(f"{'t2m RMSE (K)':<28} | {sr['persistence']['channel_rmse']['t2m']:<18.4f} | {sr['climatology']['channel_rmse']['t2m']:<18.4f} | {sr['linear_ar']['channel_rmse']['t2m']:<18.4f}")
        print(f"{'tp RMSE (mm/day)':<28} | {sr['persistence']['channel_rmse']['tp']:<18.4f} | {sr['climatology']['channel_rmse']['tp']:<18.4f} | {sr['linear_ar']['channel_rmse']['tp']:<18.4f}")
        print(f"{'u10 RMSE (m/s)':<28} | {sr['persistence']['channel_rmse']['u10']:<18.4f} | {sr['climatology']['channel_rmse']['u10']:<18.4f} | {sr['linear_ar']['channel_rmse']['u10']:<18.4f}")
        print(f"{'v10 RMSE (m/s)':<28} | {sr['persistence']['channel_rmse']['v10']:<18.4f} | {sr['climatology']['channel_rmse']['v10']:<18.4f} | {sr['linear_ar']['channel_rmse']['v10']:<18.4f}")
        print(f"{'msl RMSE (Pa)':<28} | {sr['persistence']['channel_rmse']['msl']:<18.4f} | {sr['climatology']['channel_rmse']['msl']:<18.4f} | {sr['linear_ar']['channel_rmse']['msl']:<18.4f}")
        print(f"{'tcwv RMSE (kg/m2)':<28} | {sr['persistence']['channel_rmse']['tcwv']:<18.4f} | {sr['climatology']['channel_rmse']['tcwv']:<18.4f} | {sr['linear_ar']['channel_rmse']['tcwv']:<18.4f}")
        print("-" * 90)
        print(f"{'Day 1 Mean RMSE':<28} | {sr['persistence']['lead_day_rmse']['day_1']['mean']:<18.4f} | {sr['climatology']['lead_day_rmse']['day_1']['mean']:<18.4f} | {sr['linear_ar']['lead_day_rmse']['day_1']['mean']:<18.4f}")
        print(f"{'Day 4 Mean RMSE':<28} | {sr['persistence']['lead_day_rmse']['day_4']['mean']:<18.4f} | {sr['climatology']['lead_day_rmse']['day_4']['mean']:<18.4f} | {sr['linear_ar']['lead_day_rmse']['day_4']['mean']:<18.4f}")
        print(f"{'Day 8 Mean RMSE':<28} | {sr['persistence']['lead_day_rmse']['day_8']['mean']:<18.4f} | {sr['climatology']['lead_day_rmse']['day_8']['mean']:<18.4f} | {sr['linear_ar']['lead_day_rmse']['day_8']['mean']:<18.4f}")
        print(f"{'Day 10 Mean RMSE':<28} | {sr['persistence']['lead_day_rmse']['day_10']['mean']:<18.4f} | {sr['climatology']['lead_day_rmse']['day_10']['mean']:<18.4f} | {sr['linear_ar']['lead_day_rmse']['day_10']['mean']:<18.4f}")
        print("-" * 90)
        print(f"{'Heavy-Rain CSI (10mm)':<28} | {sr['persistence']['heavy_rain_csi']:<18.4f} | {sr['climatology']['heavy_rain_csi']:<18.4f} | {sr['linear_ar']['heavy_rain_csi']:<18.4f}")
        print(f"{'Day-8 Anti-Blur Pts (max 10)':<28} | {sr['persistence']['day8_anti_blur_points']:<18.2f} | {sr['climatology']['day8_anti_blur_points']:<18.2f} | {sr['linear_ar']['day8_anti_blur_points']:<18.2f}")
        print(f"{'Latency p50 / rollout':<28} | {sr['persistence']['latency_ms_per_rollout']['p50']:<16.2f}ms | {sr['climatology']['latency_ms_per_rollout']['p50']:<16.2f}ms | {sr['linear_ar']['latency_ms_per_rollout']['p50']:<16.2f}ms")
        print(f"{'Validity Gate Errors':<28} | {len(sr['persistence']['validity_errors']):<18} | {len(sr['climatology']['validity_errors']):<18} | {len(sr['linear_ar']['validity_errors']):<18}")
        print("=" * 90)


if __name__ == "__main__":
    main()

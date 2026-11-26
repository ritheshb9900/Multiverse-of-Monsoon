"""Full official competition evaluation of Spatiotemporal Res-UNet on Validation & Test splits.

Evaluates 10-step autoregressive rollouts against:
- Persistence Baseline
- Climatology Baseline
- Linear AR Baseline

Computes official competition metrics from monsoon_r1.scoring:
- Latitude-weighted RMSE (per channel, overall, and lead-days 1, 4, 8, 10)
- Skill score vs better of persistence/climatology
- Heavy-rain CSI at 10 mm/day and CSI skill
- Forecast score (RMSE skill points + CSI skill points, max 45)
- Anti-blur variance ratio and points (max 10)
- Causality checks on Bay of Bengal heating, Arabian Sea stall, and null shock
- 10-day rollout stability and physical validity
- CPU inference latency per rollout
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from monsoon_r1.contract import CHANNELS, NC, NLAT, NLON, T_IN, SCORE_STEPS, BOX_BAY_OF_BENGAL, BOX_ARABIAN_SEA
from monsoon_r1 import scoring as S
from monsoon_r1.scoring import STD_DEFAULT
from src.baselines import PersistenceBaseline, ClimatologyBaseline, LinearARBaseline
from src.model import SpatiotemporalResUNet
from src.normalization import ChannelNormalizer
from src.rollout import AutoregressiveRollout
from scripts.evaluate_baselines import load_split_data, extract_windows

CHECKPOINT_PATH = ROOT / "artifacts" / "checkpoints" / "best_model.pt"
METRICS_OUT = ROOT / "artifacts" / "model_evaluation_metrics.json"


def evaluate_deep_model(
    rollout_mgr: AutoregressiveRollout,
    inits: list[np.ndarray],
    targets: list[np.ndarray],
    last_dates: list[int],
    steps: int = SCORE_STEPS,
) -> dict:
    """Evaluate deep learning model across all windows."""
    n_windows = len(inits)
    all_preds = []
    latencies_ms = []
    validity_errors = []

    t_start = time.perf_counter()
    for i in range(n_windows):
        init = inits[i]
        ld = last_dates[i]

        t0 = time.perf_counter()
        pred = rollout_mgr.rollout(init, ld, steps=steps)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        bad = S.validity(pred, steps=steps)
        if bad:
            validity_errors.extend(bad)

        all_preds.append(pred)

    total_eval_time = time.perf_counter() - t_start
    preds_arr = np.stack(all_preds, axis=0)      # (N, steps, 6, 32, 36)
    targets_arr = np.stack(targets, axis=0)      # (N, steps, 6, 32, 36)

    # 1. Overall latitude-weighted RMSE per channel
    channel_rmse = S.rmse_lat(preds_arr, targets_arr)  # (6,)
    mean_rmse = float(channel_rmse.mean())

    # 2. Lead-day breakdown: Day 1, 4, 8, 10
    lead_rmse = {}
    for lead in [1, 4, 8, 10]:
        idx = lead - 1
        p_day = preds_arr[:, idx]
        t_day = targets_arr[:, idx]
        lead_rmse[f"day_{lead}"] = {
            "mean": float(S.rmse_lat(p_day, t_day).mean()),
            "by_channel": {CHANNELS[c]: float(S.rmse_lat(p_day, t_day)[c]) for c in range(NC)},
        }

    # 3. Heavy-rain CSI at 10 mm/day
    pred_tp = preds_arr[:, :, 1]
    true_tp = targets_arr[:, :, 1]
    rain_csi = float(S.csi(pred_tp, true_tp, thr=S.RAIN_THRESH))

    # 4. Anti-blur variance ratio at Day 8
    var_ratios = []
    for i in range(n_windows):
        vr = S.variance_ratio(preds_arr[i, 7], targets_arr[i, 7])
        var_ratios.append(vr)
    var_ratios = np.stack(var_ratios, axis=0)
    anti_blur_pts = float(S.anti_blur_points(var_ratios, max_pts=10.0))
    mean_var_ratio = {CHANNELS[c]: float(np.nanmean(var_ratios[:, c])) for c in range(NC)}

    return {
        "model_name": "SpatiotemporalResUNet",
        "n_windows": n_windows,
        "total_eval_time_s": total_eval_time,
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
        "heavy_rain_csi": rain_csi,
        "day8_anti_blur_points": anti_blur_pts,
        "day8_mean_var_ratio": mean_var_ratio,
        "preds_arr": preds_arr,
    }


def test_perturbation_causality(rollout_mgr: AutoregressiveRollout, init: np.ndarray, last_date: int) -> dict:
    """Evaluate counterfactual perturbation responses on Day t sample."""
    # Base rollout
    base = rollout_mgr.rollout(init, last_date, steps=10)

    # Shocks
    shock_bob = S.make_shock("warm_ocean", init[-1], STD_DEFAULT)
    rollout_bob = rollout_mgr.rollout(init, last_date, steps=10, perturbation=shock_bob)

    shock_as = S.make_shock("monsoon_stall", init[-1], STD_DEFAULT)
    rollout_as = rollout_mgr.rollout(init, last_date, steps=10, perturbation=shock_as)

    # Null shock (zero delta)
    shock_null = np.zeros((NC, NLAT, NLON), dtype=np.float32)
    rollout_null = rollout_mgr.rollout(init, last_date, steps=10, perturbation=shock_null)

    # Causality checks
    res_bob = S.causality_checks(base, rollout_bob, BOX_BAY_OF_BENGAL, STD_DEFAULT)
    res_as = S.causality_checks(base, rollout_as, BOX_ARABIAN_SEA, STD_DEFAULT)
    null_ok = S.null_consistent(base, rollout_null, STD_DEFAULT)

    causality_score = S.causality_points([res_bob, res_as], null_ok=null_ok, max_pts=15.0)

    return {
        "null_consistent": null_ok,
        "bay_of_bengal_warm_ocean": res_bob,
        "arabian_sea_monsoon_stall": res_as,
        "causality_points": causality_score,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Spatiotemporal Res-UNet.")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH), help="Path to best_model.pt")
    parser.add_argument("--num-threads", type=int, default=4, help="CPU threads")
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    print("=" * 80)
    print("PHASE 4: FULL OFFICIAL EVALUATION OF SPATIOTEMPORAL RES-UNET")
    print("=" * 80)

    # 1. Load Checkpoint
    ckpt_path = Path(args.checkpoint).resolve()
    print(f"\n1. Loading checkpoint from: {ckpt_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    base_channels = ckpt.get("base_channels", 32)
    model = SpatiotemporalResUNet(base_channels=base_channels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    param_count = model.count_parameters()
    ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    print(f"  Checkpoint loaded: Epoch {ckpt.get('epoch', '?')} (Val Loss: {ckpt.get('val_loss', '?'):.5f})")
    print(f"  Model Parameters:  {param_count:,} ({ckpt_size_mb:.2f} MB on disk)")

    normalizer = ChannelNormalizer()
    rollout_mgr = AutoregressiveRollout(model, normalizer=normalizer)
    persistence = PersistenceBaseline()
    climatology = ClimatologyBaseline()

    # 2. Evaluate on Validation and Test Splits
    results = {
        "model_metadata": {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_size_mb": round(ckpt_size_mb, 2),
            "parameter_count": param_count,
            "epoch": ckpt.get("epoch"),
            "training_val_loss": ckpt.get("val_loss"),
        }
    }

    for split_name in ["val", "test"]:
        print(f"\n2. Evaluating on {split_name.upper()} split...")
        data, dates = load_split_data(split_name)
        inits, targets, last_dates = extract_windows(data, dates)
        targets_arr = np.stack(targets, axis=0)

        # Evaluate Deep Learning Model
        print(f"  Running 10-step autoregressive rollouts for {len(inits)} windows...")
        res_deep = evaluate_deep_model(rollout_mgr, inits, targets, last_dates)

        # Baseline predictions for relative skill scoring
        preds_p = np.stack([persistence.predict(init) for init in inits], axis=0)
        preds_c = np.stack([climatology.predict(ld) for ld in last_dates], axis=0)

        # Relative Skill vs best baseline
        skill_dict = S.skill_vs_best_ref(res_deep["preds_arr"], targets_arr, preds_p, preds_c)
        res_deep["skill_vs_best_ref"] = {CHANNELS[c]: float(skill_dict["ss"][c]) for c in range(NC)}
        res_deep["mean_skill_score"] = float(np.nanmean(skill_dict["ss"]))

        # CSI Skill
        csi_p = float(S.csi(preds_p[:, :, 1], targets_arr[:, :, 1]))
        csi_c = float(S.csi(preds_c[:, :, 1], targets_arr[:, :, 1]))
        csi_m = res_deep["heavy_rain_csi"]
        res_deep["csi_skill"] = float(S.csi_skill(csi_m, csi_p, csi_c))

        # Official Forecast Points (up to 45 pts: 30 RMSE + 15 CSI)
        # Window-level SS and CSI SS
        window_ss = []
        window_csi_ss = []
        for w in range(len(inits)):
            w_skill = S.skill_vs_best_ref(
                res_deep["preds_arr"][w:w+1],
                targets_arr[w:w+1],
                preds_p[w:w+1],
                preds_c[w:w+1],
            )
            window_ss.append(float(np.nanmean(w_skill["ss"])))
            
            w_csi_m = S.csi(res_deep["preds_arr"][w:w+1, :, 1], targets_arr[w:w+1, :, 1])
            w_csi_p = S.csi(preds_p[w:w+1, :, 1], targets_arr[w:w+1, :, 1])
            w_csi_c = S.csi(preds_c[w:w+1, :, 1], targets_arr[w:w+1, :, 1])
            window_csi_ss.append(S.csi_skill(w_csi_m, w_csi_p, w_csi_c))

        fc_pts = S.forecast_points(window_ss, window_csi_ss)
        res_deep["forecast_points"] = fc_pts

        # Clean large prediction array before serialization
        del res_deep["preds_arr"]
        results[split_name] = res_deep

    # 3. Test Counterfactual Perturbation Dynamics
    print("\n3. Testing Physical Perturbation Dynamics (Counterfactual Causality)...")
    test_data, test_dates = load_split_data("test")
    sample_init = test_data[150:153]  # Mid-monsoon test sample
    sample_date = test_dates[152]
    causality_res = test_perturbation_causality(rollout_mgr, sample_init, sample_date)
    results["causality"] = causality_res

    # Save to JSON
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full evaluation metrics to: {METRICS_OUT}")

    # Print Formatted Results
    print("\n" + "=" * 90)
    print("FINAL BENCHMARK COMPARISON: SPATIOTEMPORAL RES-UNET VS BASELINES")
    print("=" * 90)
    for sname in ["val", "test"]:
        r = results[sname]
        print(f"\n--- {sname.upper()} SET ({r['n_windows']} Windows) ---")
        print(f"Overall Mean RMSE:               {r['overall_rmse']:.4f}")
        print(f"  • Day 1 Mean RMSE:             {r['lead_day_rmse']['day_1']['mean']:.4f}")
        print(f"  • Day 4 Mean RMSE:             {r['lead_day_rmse']['day_4']['mean']:.4f}")
        print(f"  • Day 8 Mean RMSE:             {r['lead_day_rmse']['day_8']['mean']:.4f}")
        print(f"  • Day 10 Mean RMSE:            {r['lead_day_rmse']['day_10']['mean']:.4f}")
        print(f"Heavy-Rain CSI (10mm):           {r['heavy_rain_csi']:.4f}")
        print(f"Forecast Skill Points (max 45):  {r['forecast_points']['points']:.2f} / 45.0 (RMSE: {r['forecast_points']['rmse_pts']:.2f}, CSI: {r['forecast_points']['csi_pts']:.2f})")
        print(f"Anti-Blur Points (max 10):       {r['day8_anti_blur_points']:.2f} / 10.0")
        print(f"Inference Latency (p50):         {r['latency_ms_per_rollout']['p50']:.2f} ms")
        print(f"Validity Gate Errors:            {len(r['validity_errors'])}")

    print(f"\nPerturbation Causality Score:    {causality_res['causality_points']:.2f} / 15.0")
    print(f"Null Shock Consistent:           {causality_res['null_consistent']}")
    print("=" * 90)


if __name__ == "__main__":
    main()

"""Full-test evaluation of the three base learned models with SSIM/PSNR.

Same checkpoints and 2,509 traces as ``R3_eval_base_full.py`` but adds PSNR and
SSIM so the main comparison table and Figure 2 can keep the six-metric panel
set while replacing PSNR with zero-mean SNR as appropriate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity as ssim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "R2_C3_statistics"))

import common  # noqa: E402
import config  # noqa: E402

MODELS = ["LARA", "GeneralizedAutoencoder", "AE_PureConcat"]
CRS = [2, 3, 5, 10, 15, 20, 30, 50, 60, 100]


def batch_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for a batch of shape (N, L)."""
    mse = np.mean((x - y) ** 2, axis=1)
    power = np.mean(x ** 2, axis=1)
    snr = 10.0 * np.log10(power / (mse + 1e-12))
    psnr = 20.0 * np.log10(1.0 / np.sqrt(mse + 1e-12))

    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    mse_zm = np.mean((xc - yc) ** 2, axis=1)
    power_zm = np.mean(xc ** 2, axis=1)
    snr_zm = 10.0 * np.log10(power_zm / (mse_zm + 1e-12))

    n = len(x)
    cc = np.empty(n)
    ssim_v = np.empty(n)
    for i in range(n):
        xi, yi = x[i], y[i]
        cc[i] = (float(np.corrcoef(xi, yi)[0, 1])
                 if np.std(xi) > 0 and np.std(yi) > 0 else 0.0)
        ssim_v[i] = float(ssim(xi, yi, data_range=1.0))
    mae = np.mean(np.abs(x - y), axis=1)
    return {"snr": snr, "snr_zm": snr_zm, "cc": cc, "mse": mse,
            "mae": mae, "psnr": psnr, "ssim": ssim_v}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-eval", type=int, default=None)
    parser.add_argument("--ckpt-dir", default=os.path.join(
        ROOT, "R2_C1_ablation", "ckpts"))
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs", "base_full_metrics"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() - 2))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()
    test_data, test_idx, _ = common.load_test_subset(
        config.CSV_PATH, config.H5_PATH, n_eval=args.n_eval, verify_lengths=False)
    n = len(test_data)
    print(f"loaded {n} test traces, device=cpu, threads={args.threads}", flush=True)

    device = torch.device("cpu")
    summary_rows = []
    per_trace_frames = []
    keys = ("snr", "snr_zm", "cc", "mse", "mae", "psnr", "ssim")

    for model_name in MODELS:
        for cr in CRS:
            t0 = time.time()
            ckpt = common.best_file(args.ckpt_dir, model_name, cr)
            if not os.path.exists(ckpt):
                print(f"[skip] missing {ckpt}", flush=True)
                continue
            model = common.build_model(model_name, cr)
            common.load_weights(model, ckpt, device)
            model.eval()

            vals = {k: [] for k in keys}
            with torch.no_grad():
                for start in range(0, n, args.batch_size):
                    xb = torch.as_tensor(test_data[start:start + args.batch_size],
                                         dtype=torch.float32, device=device)
                    yb = model(xb).cpu().numpy()[:, 0, :].astype(np.float64)
                    xb_np = xb.cpu().numpy()[:, 0, :].astype(np.float64)
                    m = batch_metrics(xb_np, yb)
                    for k in keys:
                        vals[k].append(m[k])

            vals = {k: np.concatenate(v) for k, v in vals.items()}
            for ti in range(n):
                per_trace_frames.append({
                    "model": model_name,
                    "cr": cr,
                    "trace_index": ti,
                    "pool_index": int(test_idx[ti]),
                    **{k: float(vals[k][ti]) for k in keys},
                })
            row = {
                "model": model_name,
                "cr": cr,
                "n": n,
                "snr_mean": float(np.mean(vals["snr"])),
                "snr_std": float(np.std(vals["snr"], ddof=1)),
                "snr_zm_mean": float(np.mean(vals["snr_zm"])),
                "snr_zm_std": float(np.std(vals["snr_zm"], ddof=1)),
                "cc_mean": float(np.mean(vals["cc"])),
                "mse_mean": float(np.mean(vals["mse"])),
                "mae_mean": float(np.mean(vals["mae"])),
                "psnr_mean": float(np.mean(vals["psnr"])),
                "ssim_mean": float(np.mean(vals["ssim"])),
            }
            summary_rows.append(row)
            print(
                f"{model_name:22s} CR={cr:3d} SNR={row['snr_mean']:6.2f} "
                f"zmSNR={row['snr_zm_mean']:6.2f} CC={row['cc_mean']:.4f} "
                f"SSIM={row['ssim_mean']:.4f} ({time.time() - t0:.1f}s)", flush=True)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(args.out_dir, "base_full_metrics_summary.csv"), index=False)
    per_trace = pd.DataFrame(per_trace_frames)
    per_trace.to_csv(os.path.join(args.out_dir, "base_full_metrics_per_trace.csv"), index=False)
    meta = {
        "n_traces": n,
        "n_eval": args.n_eval,
        "ckpt_dir": os.path.abspath(args.ckpt_dir),
        "models": MODELS,
        "crs": CRS,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    with open(os.path.join(args.out_dir, "base_full_metrics_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {len(summary)} summary rows and {len(per_trace)} per-trace rows "
          f"to {args.out_dir} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

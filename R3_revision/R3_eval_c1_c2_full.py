"""Full-test evaluation of C1 component-ablation and C2 unified-budget arms.

Uses the checkpoints returned in ``Final GPU Run`` (trained with the LARA recipe
and identical data splits) and evaluates them on all 2,509 held-out STEAD test
traces.  For every arm x CR it stores SNR, zero-mean SNR, correlation, MSE, MAE
and PSNR.  SSIM is omitted here because the C1/C2 tables only need SNR,
zero-mean SNR, correlation, parameter count and FLOPs.

Outputs in ``--out-dir``:
    c1_full_results.csv / c1_full_per_trace.csv.gz
    c2_full_results.csv / c2_full_per_trace.csv.gz
    c1_c2_full_meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C1_DIR = os.path.join(ROOT, "Final GPU Run", "R2_C1_ablation")
C2_DIR = os.path.join(ROOT, "Final GPU Run", "R2_C2_training_budget")
sys.path.insert(0, os.path.join(ROOT, "R2_C3_statistics"))
sys.path.insert(0, C1_DIR)

import common  # noqa: E402
import config  # noqa: E402

C1_ARMS = {
    "Full_LARA": {
        "flags": {"use_residual": True, "use_attention": True,
                  "fill_funnel": True, "use_stage3": True},
        "crs": [2, 5, 10, 20, 50, 100],
    },
    "No_Residual": {
        "flags": {"use_residual": False, "use_attention": True,
                  "fill_funnel": True, "use_stage3": True},
        "crs": [2, 5, 10, 20, 50, 100],
    },
    "No_Attention": {
        "flags": {"use_residual": True, "use_attention": False,
                  "fill_funnel": True, "use_stage3": True},
        "crs": [2, 5, 10, 20, 50, 100],
    },
    "No_Filled_Bottleneck": {
        "flags": {"use_residual": True, "use_attention": True,
                  "fill_funnel": False, "use_stage3": True},
        "crs": [2, 5, 10, 20, 50, 100],
    },
    "No_Third_Block": {
        "flags": {"use_residual": True, "use_attention": True,
                  "fill_funnel": True, "use_stage3": False},
        "crs": [50, 60, 100],
    },
}
C2_MODELS = ["GeneralizedAutoencoder", "AE_PureConcat"]
C2_CRS = [2, 10, 20, 50, 100]


def batch_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    mse = np.mean((x - y) ** 2, axis=1)
    power = np.mean(x ** 2, axis=1)
    snr = 10.0 * np.log10(power / (mse + 1e-12))
    psnr = 20.0 * np.log10(1.0 / np.sqrt(mse + 1e-12))

    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    mse_zm = np.mean((xc - yc) ** 2, axis=1)
    power_zm = np.mean(xc ** 2, axis=1)
    snr_zm = 10.0 * np.log10(power_zm / (mse_zm + 1e-12))

    cc = np.array([
        np.corrcoef(x[i], y[i])[0, 1]
        if np.std(x[i]) > 0 and np.std(y[i]) > 0 else 0.0
        for i in range(len(x))
    ])
    mae = np.mean(np.abs(x - y), axis=1)
    return {"snr": snr, "snr_zm": snr_zm, "cc": cc,
            "mse": mse, "mae": mae, "psnr": psnr}


def evaluate_model(model, test_data, device, batch_size, label, keys):
    model.eval()
    vals = {k: [] for k in keys}
    with torch.no_grad():
        for start in range(0, len(test_data), batch_size):
            xb = torch.as_tensor(test_data[start:start + batch_size],
                                 dtype=torch.float32, device=device)
            yb = model(xb).cpu().numpy()[:, 0, :].astype(np.float64)
            xb_np = xb.cpu().numpy()[:, 0, :].astype(np.float64)
            m = batch_metrics(xb_np, yb)
            for k in keys:
                vals[k].append(m[k])
    vals = {k: np.concatenate(v) for k, v in vals.items()}
    row = {
        "n": len(test_data),
        "snr_mean": float(np.mean(vals["snr"])),
        "snr_std": float(np.std(vals["snr"], ddof=1)),
        "snr_zm_mean": float(np.mean(vals["snr_zm"])),
        "snr_zm_std": float(np.std(vals["snr_zm"], ddof=1)),
        "cc_mean": float(np.mean(vals["cc"])),
        "mse_mean": float(np.mean(vals["mse"])),
        "mae_mean": float(np.mean(vals["mae"])),
        "psnr_mean": float(np.mean(vals["psnr"])),
    }
    print(f"  {label}: SNR={row['snr_mean']:.3f} dB, zmSNR={row['snr_zm_mean']:.3f}, "
          f"CC={row['cc_mean']:.4f}", flush=True)
    return row, vals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["c1", "c2", "all"], default="all")
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs", "c1_c2_fulltest"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument("--n-eval", type=int, default=None)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    # High-ratio LARA checkpoints contain many subnormal float32 weights.
    # Flush-to-zero is how the GPU evaluations ran and avoids pathological
    # CPU slowdowns (seconds per trace) without changing reported accuracy.
    torch.set_flush_denormal(True)
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()
    test_data, test_idx, _ = common.load_test_subset(
        config.CSV_PATH, config.H5_PATH, n_eval=args.n_eval, verify_lengths=False)
    n = len(test_data)
    print(f"loaded {n} test traces, threads={args.threads}", flush=True)
    device = torch.device("cpu")
    keys = ("snr", "snr_zm", "cc", "mse", "mae", "psnr")
    meta = {
        "n_traces": n,
        "n_eval": args.n_eval,
        "test_indices_sha256_note": "assigned via common.load_test_subset, same order as base_full_test",
        "ckpt_c1": os.path.join(C1_DIR, "ckpts"),
        "ckpt_c2": os.path.join(C2_DIR, "ckpts"),
        "threads": args.threads,
        "batch_size": args.batch_size,
    }

    if args.part in ("c1", "all"):
        t_part = time.time()
        rows, frames = [], []
        ckpt_dir = os.path.join(C1_DIR, "ckpts")
        for arm, spec in C1_ARMS.items():
            for cr in spec["crs"]:
                ckpt = os.path.join(ckpt_dir, f"best_{arm}_cr{cr}.pth")
                if not os.path.exists(ckpt):
                    print(f"[skip] missing {ckpt}", flush=True)
                    continue
                label = f"C1 {arm} CR={cr}"
                print(f"[eval] {label}", flush=True)
                t0 = time.time()
                model = common.LARA(cr, **spec["flags"])
                common.load_weights(model, ckpt, device)
                row, vals = evaluate_model(model, test_data, device,
                                           args.batch_size, label, keys)
                row = {"arm": arm, "cr": cr, "checkpoint": os.path.relpath(ckpt, ROOT), **row}
                rows.append(row)
                frames.append(pd.DataFrame({
                    "arm": arm, "cr": cr, "trace_index": np.arange(n),
                    "pool_index": test_idx,
                    **{k: vals[k] for k in keys},
                }))
                print(f"    done in {time.time() - t0:.1f}s", flush=True)
        c1 = pd.DataFrame(rows)
        c1.to_csv(os.path.join(args.out_dir, "c1_full_results.csv"), index=False)
        pd.concat(frames, ignore_index=True).to_csv(
            os.path.join(args.out_dir, "c1_full_per_trace.csv.gz"), index=False,
            compression="gzip")
        print(f"C1 finished {len(c1)} rows in {time.time() - t_part:.1f}s", flush=True)

    if args.part in ("c2", "all"):
        t_part = time.time()
        rows, frames = [], []
        ckpt_dir = os.path.join(C2_DIR, "ckpts")
        for model_name in C2_MODELS:
            for cr in C2_CRS:
                ckpt = os.path.join(ckpt_dir, f"best_{model_name}_unified_cr{cr}.pth")
                if not os.path.exists(ckpt):
                    print(f"[skip] missing {ckpt}", flush=True)
                    continue
                label = f"C2 {model_name} unified CR={cr}"
                print(f"[eval] {label}", flush=True)
                t0 = time.time()
                model = common.build_model(model_name, cr)
                common.load_weights(model, ckpt, device)
                row, vals = evaluate_model(model, test_data, device,
                                           args.batch_size, label, keys)
                row = {"model": model_name, "cr": cr,
                       "recipe": "unified_LARA_recipe",
                       "checkpoint": os.path.relpath(ckpt, ROOT), **row}
                rows.append(row)
                frames.append(pd.DataFrame({
                    "model": model_name, "cr": cr, "trace_index": np.arange(n),
                    "pool_index": test_idx,
                    **{k: vals[k] for k in keys},
                }))
                print(f"    done in {time.time() - t0:.1f}s", flush=True)
        c2 = pd.DataFrame(rows)
        c2.to_csv(os.path.join(args.out_dir, "c2_full_results.csv"), index=False)
        pd.concat(frames, ignore_index=True).to_csv(
            os.path.join(args.out_dir, "c2_full_per_trace.csv.gz"), index=False,
            compression="gzip")
        print(f"C2 finished {len(c2)} rows in {time.time() - t_part:.1f}s", flush=True)

    meta["elapsed_seconds"] = round(time.time() - t_all, 1)
    with open(os.path.join(args.out_dir, "c1_c2_full_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote outputs to {args.out_dir} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

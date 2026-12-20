"""Mean-removed wavelet baseline with per-trace mean side information.

This script evaluates the nominal-latent wavelet baseline used in the paper
(level-6 DWT, keep the 1500/CR largest-magnitude coefficients, invert) and two
mean-removed variants:

1. ``raw``: the published baseline on [0, 1]-normalised traces.
2. ``mean_removed``: subtract the per-trace sample mean before the DWT and do
   not restore it.
3. ``mean_sideinfo``: subtract the per-trace mean, apply the same top-K DWT
   approximation, and add the mean back at reconstruction. The mean is counted
   as 32-bit side information per trace (float32).

Metrics:
- ``snr``: the paper's original per-trace SNR on [0, 1]-normalised traces,
  ``10 log10(mean(x^2) / mean((x - y)^2))``.
- ``snr_zm``: zero-mean SNR, computed after centring both x and y on their own
  per-trace means, ``10 log10(mean((x - mean(x))^2) /
  mean(((x - mean(x)) - (y - mean(y)))^2))``.
- ``cc``: Pearson correlation.
- ``mse`` and ``mae``: on [0, 1]-normalised traces.

The coefficient payload is treated as float64 coefficients, matching the
published nominal baseline. Counting a 32-bit mean side-information value gives
an effective coefficient ratio ``1500 / (K + 0.5)`` when coefficients are
float64; this is saved as ``effective_cr_32bit_mean``. The SNR values do not
depend on the side-information bit length; only the effective rate does.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pywt
from skimage.metrics import structural_similarity as sk_ssim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "R2_C3_statistics"))

import common  # noqa: E402
import config  # noqa: E402

WAVELETS = ["db4", "sym8", "coif3"]
CRS = [2, 3, 5, 10, 15, 20, 30, 50, 60, 100]
SIDE_BITS = 32


def nominal_reconstruct(signal: np.ndarray, wavelet: str, cr: int,
                        remove_mean: bool = False) -> tuple[np.ndarray, int]:
    """Return one reconstructed trace and the number of retained coeffs."""
    y = signal - np.mean(signal) if remove_mean else signal
    coeffs = pywt.wavedec(y, wavelet, level=6)
    flat = np.concatenate([c.flatten() for c in coeffs])
    k = max(1, len(signal) // cr)
    ordered = np.sort(np.abs(flat))[::-1]
    threshold = ordered[k] if len(ordered) > k else 0.0
    kept = [c * (np.abs(c) > threshold) for c in coeffs]
    rec = pywt.waverec(kept, wavelet)
    if len(rec) > len(signal):
        rec = rec[:len(signal)]
    elif len(rec) < len(signal):
        rec = np.pad(rec, (0, len(signal) - len(rec)))
    return rec, k


def metrics(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    mse = np.mean((x - y) ** 2, axis=1)
    power = np.mean(x ** 2, axis=1)
    snr = 10.0 * np.log10(power / (mse + 1e-12))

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
    ssim_v = np.array([
        float(sk_ssim(x[i], y[i], data_range=1.0)) for i in range(len(x))
    ])
    psnr = 20.0 * np.log10(1.0 / np.sqrt(mse + 1e-12))
    mae = np.mean(np.abs(x - y), axis=1)
    return {"snr": snr, "snr_zm": snr_zm, "cc": cc, "mse": mse,
            "mae": mae, "psnr": psnr, "ssim": ssim_v}


def evaluate_variant(x: np.ndarray, wavelet: str, cr: int,
                     variant: str) -> tuple[np.ndarray, int]:
    save_mean = variant == "mean_sideinfo"
    recs = []
    kept = None
    for trace in x:
        y, k = nominal_reconstruct(trace, wavelet, cr, remove_mean=(variant != "raw"))
        if save_mean:
            y = y + np.mean(trace)
        recs.append(y)
        kept = k
    return np.asarray(recs, dtype=np.float64), int(kept)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-eval", type=int, default=None,
                        help="number of test traces; default: all 2,509")
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    test_data, test_idx, _ = common.load_test_subset(
        config.CSV_PATH, config.H5_PATH, n_eval=args.n_eval,
        verify_lengths=False)
    x = test_data[:, 0, :].astype(np.float64)
    n = len(x)
    print(f"loaded {n} test traces; evaluating {len(WAVELETS)} wavelets x {len(CRS)} CRs")

    rows = []
    per_trace_frames = []
    for wavelet in WAVELETS:
        for cr in CRS:
            for variant in ("raw", "mean_removed", "mean_sideinfo"):
                rec, k = evaluate_variant(x, wavelet, cr, variant)
                m = metrics(x, rec)
                payload_bits = 64.0 * k
                side_bits = SIDE_BITS if variant == "mean_sideinfo" else 0
                effective_cr = (1500.0 * 64.0) / (payload_bits + side_bits)
                row = {
                    "wavelet": wavelet,
                    "variant": variant,
                    "cr": cr,
                    "n": n,
                    "K": k,
                    "side_bits_per_trace": side_bits,
                    "effective_cr_float64_payload": effective_cr,
                    "snr_mean": float(np.mean(m["snr"])),
                    "snr_std": float(np.std(m["snr"], ddof=1)),
                    "snr_zm_mean": float(np.mean(m["snr_zm"])),
                    "snr_zm_std": float(np.std(m["snr_zm"], ddof=1)),
                    "cc_mean": float(np.mean(m["cc"])),
                    "mse_mean": float(np.mean(m["mse"])),
                    "mae_mean": float(np.mean(m["mae"])),
                    "psnr_mean": float(np.mean(m["psnr"])),
                    "ssim_mean": float(np.mean(m["ssim"])),
                }
                rows.append(row)
                for ti in range(n):
                    per_trace_frames.append({
                        "wavelet": wavelet,
                        "variant": variant,
                        "cr": cr,
                        "trace_index": ti,
                        "pool_index": int(test_idx[ti]),
                        "snr": float(m["snr"][ti]),
                        "snr_zm": float(m["snr_zm"][ti]),
                        "cc": float(m["cc"][ti]),
                        "mse": float(m["mse"][ti]),
                        "mae": float(m["mae"][ti]),
                        "psnr": float(m["psnr"][ti]),
                        "ssim": float(m["ssim"][ti]),
                    })
                print(f"  {wavelet:4s} CR={cr:3d} {variant:13s}"
                      f" snr={row['snr_mean']:6.2f} snr_zm={row['snr_zm_mean']:6.2f}"
                      f" cc={row['cc_mean']:.4f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out_dir, "wavelet_mean_removed_summary.csv"), index=False)
    per_trace = pd.DataFrame(per_trace_frames)
    per_trace.to_csv(os.path.join(args.out_dir, "wavelet_mean_removed_per_trace.csv"), index=False)
    meta = {
        "n_traces": n,
        "use_all_test": args.n_eval is None,
        "n_eval": args.n_eval,
        "wavelets": WAVELETS,
        "crs": CRS,
        "variants": ["raw", "mean_removed", "mean_sideinfo"],
        "side_bits_per_trace": SIDE_BITS,
        "source_bits_per_sample": 32,
        "nominal_payload_bits_per_coeff": 64,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "wavelet_mean_removed_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"wrote {len(summary)} aggregate rows and {len(per_trace)} per-trace rows "
          f"to {args.out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

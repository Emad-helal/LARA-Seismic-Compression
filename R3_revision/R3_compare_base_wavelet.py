"""Compare base models and mean-removed wavelet baseline on the same test set.

Inputs:
- ``base_full_test_summary.csv``, ``base_full_test_per_trace.csv``
- ``wavelet_mean_removed_summary.csv``, ``wavelet_mean_removed_per_trace.csv``

Outputs in ``--out-dir``:
- ``method_comparison_summary.csv``: per CR, standard SNR, zero-mean SNR and CC
  for LARA, the two learned baselines, the best raw wavelet, and the best
  mean-removed wavelet (with 32-bit mean side information).
- ``paired_lara_vs_mean_removed_wavelet.csv``: paired per-trace differences at
  each CR, with bootstrap CI and Wilcoxon / paired t-test p-values.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(v: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def best_wavelet_rows(per_trace: pd.DataFrame, variant: str,
                      metric: str = "snr") -> pd.DataFrame:
    """Return a per-trace frame for the wavelet with highest mean metric at each CR."""
    sub = per_trace[per_trace["variant"] == variant]
    picks = (
        sub.groupby(["cr", "wavelet"])[metric].mean()
        .reset_index()
        .sort_values(["cr", metric], ascending=[True, False])
        .groupby("cr")
        .head(1)
    )
    out = []
    for _, row in picks.iterrows():
        part = sub[(sub["cr"] == row["cr"]) & (sub["wavelet"] == row["wavelet"])].copy()
        part["wavelet_selected"] = row["wavelet"]
        out.append(part)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    parser.add_argument("--base-dir", default=os.path.join(base, "base_full_test"))
    parser.add_argument("--wavelet-dir", default=base)
    parser.add_argument("--out-dir", default=os.path.join(base, "comparison"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    bs = pd.read_csv(os.path.join(args.base_dir, "base_full_test_summary.csv"))
    bp = pd.read_csv(os.path.join(args.base_dir, "base_full_test_per_trace.csv"))
    ws = pd.read_csv(os.path.join(args.wavelet_dir, "wavelet_mean_removed_summary.csv"))
    wp = pd.read_csv(os.path.join(args.wavelet_dir, "wavelet_mean_removed_per_trace.csv"))

    rows = []
    for cr in sorted(ws["cr"].unique()):
        for model in ["LARA", "GeneralizedAutoencoder", "AE_PureConcat"]:
            r = bs[(bs["model"] == model) & (bs["cr"] == cr)].iloc[0]
            rows.append({
                "method": model, "variant": "learned", "cr": cr,
                "snr_mean": r["snr_mean"], "snr_zm_mean": r["snr_zm_mean"],
                "cc_mean": r["cc_mean"], "mse_mean": r["mse_mean"], "mae_mean": r["mae_mean"],
            })
        for variant in ["raw", "mean_sideinfo"]:
            sub = ws[(ws["cr"] == cr) & (ws["variant"] == variant)]
            r = sub.sort_values("snr_mean", ascending=False).iloc[0]
            rows.append({
                "method": f"Wavelet_{r['wavelet']}_{variant}", "variant": variant, "cr": cr,
                "snr_mean": r["snr_mean"], "snr_zm_mean": r["snr_zm_mean"],
                "cc_mean": r["cc_mean"], "mse_mean": r["mse_mean"], "mae_mean": r["mae_mean"],
            })
    comp = pd.DataFrame(rows).sort_values(["cr", "snr_mean"], ascending=[True, False])
    comp.to_csv(os.path.join(args.out_dir, "method_comparison_summary.csv"), index=False)

    lara = bp[bp["model"] == "LARA"].copy()
    wave = best_wavelet_rows(wp, "mean_sideinfo", "snr")
    paired_rows = []
    for cr in sorted(lara["cr"].unique()):
        ll = lara[lara["cr"] == cr].sort_values("trace_index")
        ww = wave[wave["cr"] == cr].sort_values("trace_index")
        if len(ll) != len(ww):
            continue
        for metric in ["snr", "snr_zm", "cc"]:
            d = ww[metric].to_numpy() - ll[metric].to_numpy()  # wavelet - LARA
            ci_lo, ci_hi = bootstrap_ci(d)
            try:
                p_w = float(stats.wilcoxon(d).pvalue)
            except Exception:
                p_w = float("nan")
            try:
                p_t = float(stats.ttest_rel(ww[metric], ll[metric]).pvalue)
            except Exception:
                p_t = float("nan")
            paired_rows.append({
                "cr": cr, "wavelet": ww["wavelet_selected"].iloc[0], "metric": metric,
                "n_pairs": len(d), "lara_mean": float(ll[metric].mean()),
                "wavelet_mean": float(ww[metric].mean()),
                "diff_wavelet_minus_lara": float(d.mean()),
                "ci_low": ci_lo, "ci_high": ci_hi,
                "p_wilcoxon": p_w, "p_ttest": p_t,
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(os.path.join(args.out_dir, "paired_lara_vs_mean_removed_wavelet.csv"), index=False)

    print("Method comparison (SNR / zero-mean SNR / CC):")
    print(comp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nPaired wavelet - LARA:")
    print(paired.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()

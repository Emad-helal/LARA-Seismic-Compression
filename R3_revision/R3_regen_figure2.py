"""Regenerate Figure 2 from the full-test R3 result tables.

Six panels: SNR, zero-mean SNR, correlation, SSIM, MSE, MAE.  The learned
models use the full 2,509-trace base evaluation; the wavelet curves are the
best mean-removed wavelet at each ratio and the same wavelet family under the
raw min--max pipeline.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(OUT, "figure2"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    base = pd.read_csv(os.path.join(OUT, "base_full_metrics", "base_full_metrics_summary.csv"))
    wave = pd.read_csv(os.path.join(OUT, "wavelet_mean_removed_summary.csv"))

    best = (wave[wave["variant"] == "mean_sideinfo"]
            .sort_values("snr_mean", ascending=False)
            .groupby("cr").head(1).sort_values("cr"))
    raw_rows = []
    for _, r in best.iterrows():
        raw = wave[(wave["cr"] == r["cr"]) & (wave["variant"] == "raw")
                   & (wave["wavelet"] == r["wavelet"])].iloc[0]
        raw_rows.append(raw)
    raw = pd.DataFrame(raw_rows).sort_values("cr")

    learned = [("LARA", "LARA", "#1f77b4", "o"),
               ("GeneralizedAutoencoder", "Generalized AE", "#d62728", "s"),
               ("AE_PureConcat", "AE PureConcat", "#2ca02c", "^")]
    metrics = [
        ("snr_mean", "SNR (dB)", False),
        ("snr_zm_mean", "Zero-mean SNR (dB)", False),
        ("cc_mean", "Correlation", False),
        ("ssim_mean", "SSIM", False),
        ("mse_mean", "MSE", True),
        ("mae_mean", "MAE", True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.4), sharex=True)
    axes = axes.ravel()
    for ax, (col, label, use_log) in zip(axes, metrics):
        for model, lab, color, marker in learned:
            sub = base[base["model"] == model].sort_values("cr")
            ax.plot(sub["cr"], sub[col], marker=marker, color=color,
                    markersize=5.2, linewidth=1.6, label=lab)
        ax.plot(best["cr"], best[col], marker="D", color="#9467bd",
                markersize=5.6, linewidth=1.7,
                label="Best mean-removed wavelet")
        ax.plot(raw["cr"], raw[col], marker="v", color="#7f7f7f",
                markersize=5.0, linewidth=1.5, linestyle="--",
                label="Raw wavelet (same family)")
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 50, 100])
        ax.set_xticklabels(["2", "5", "10", "20", "50", "100"], fontsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_xlabel("Compression ratio", fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        if use_log:
            ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25, linewidth=0.6)
        ax.set_title(label, fontsize=10.5, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.5,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0, 0.105, 1, 1])
    eps = os.path.join(args.out_dir, "comprehensive_metrics_comparison.eps")
    png = os.path.join(args.out_dir, "comprehensive_metrics_comparison.png")
    fig.savefig(eps, format="eps", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", eps)
    print("saved", png)


if __name__ == "__main__":
    main()

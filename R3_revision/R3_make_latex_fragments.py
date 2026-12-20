"""Generate LaTeX table row fragments from the full-test R3 CSVs."""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CMP = os.path.join(OUT, "comparison")
FRAG = os.path.join(OUT, "fragments")
os.makedirs(FRAG, exist_ok=True)

CRS = [2, 3, 5, 10, 15, 20, 30, 50, 60, 100]


def fmt_p(log10p: float) -> str:
    if not np.isfinite(log10p) or log10p < -300.0:
        return r"$<10^{-300}$"
    if log10p >= 0:
        return r"$1.0$"
    exp = int(math.floor(log10p))
    mant = 10.0 ** (log10p - exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return rf"${mant:.2f}\times10^{{{exp}}}$"


def main() -> None:
    bs = pd.read_csv(os.path.join(OUT, "base_full_test", "base_full_test_summary.csv"))
    ws = pd.read_csv(os.path.join(OUT, "wavelet_mean_removed_summary.csv"))
    best = (ws[ws["variant"] == "mean_sideinfo"]
            .sort_values("snr_mean", ascending=False).groupby("cr").head(1).set_index("cr"))

    model_labels = {
        "LARA": "LARA",
        "GeneralizedAutoencoder": "Gen.\\ Autoencoder",
        "AE_PureConcat": "AE\\_PureConcat",
    }
    lines = []
    for panel_name, crs in (("low", [2, 3, 5, 10, 15, 20]), ("high", [30, 50, 60, 100])):
        for model in ["LARA", "GeneralizedAutoencoder", "AE_PureConcat"]:
            sub = bs[bs["model"] == model].set_index("cr")
            snr = " & ".join(
                f"{sub.loc[c, 'snr_mean']:.2f} ({sub.loc[c, 'snr_std']:.2f})" for c in crs)
            zm = " & ".join(f"{sub.loc[c, 'snr_zm_mean']:.2f}" for c in crs)
            cc = " & ".join(f"{sub.loc[c, 'cc_mean']:.4f}" for c in crs)
            lines.append(f"\\multirow{{3}}{{*}}{{{model_labels[model]}}} & SNR ($\\sigma$) & {snr} \\\\")
            lines.append(f" & $\\mathrm{{SNR}}^{{\\mathrm{{zm}}}}$ & {zm} \\\\")
            lines.append(f" & CC & {cc} \\\\")
            lines.append("\\addlinespace")
        snr = " & ".join(
            f"{best.loc[c, 'snr_mean']:.2f} ({best.loc[c, 'snr_std']:.2f})" for c in crs)
        zm = " & ".join(f"{best.loc[c, 'snr_zm_mean']:.2f}" for c in crs)
        cc = " & ".join(f"{best.loc[c, 'cc_mean']:.4f}" for c in crs)
        lines.append(f"\\multirow{{3}}{{*}}{{$\\text{{Wavelet}}_{{\\text{{mean-rem}}}}$}} & SNR ($\\sigma$) & {snr} \\\\")
        lines.append(f" & $\\mathrm{{SNR}}^{{\\mathrm{{zm}}}}$ & {zm} \\\\")
        lines.append(f" & CC & {cc} \\\\")
        text = "\n".join(lines) + "\n"
        with open(os.path.join(FRAG, f"table1_{panel_name}.tex"), "w", encoding="utf-8") as fh:
            fh.write(text)
        lines = []

    # Table 2: raw vs mean-removed wavelet, same wavelet family at each ratio.
    rv = pd.read_csv(os.path.join(CMP, "raw_vs_meanremoved_wavelet.csv"))
    rows = []
    for _, r in rv.iterrows():
        rows.append(
            f"{int(r.cr)} & {r.wavelet.upper()} & {r.snr_raw:.2f} & {r.zm_raw:.2f} & "
            f"{r.cc_raw:.3f} & {r.snr_mean_removed:.2f} & {r.zm_mean_removed:.2f} & "
            f"{r.cc_mean_removed:.3f} & ${r.delta_snr:+.2f}$ \\\\")
    with open(os.path.join(FRAG, "table2_rows.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")

    # Paired baseline table (LARA minus best learned).
    ldf = pd.read_csv(os.path.join(CMP, "paired_lara_vs_learned_fulltest.csv"))
    ldf = ldf[ldf["metric"] == "snr"].set_index("cr")
    rows = []
    for c in CRS:
        r = ldf.loc[c]
        rows.append(
            f"{c} & {r.lara_mean:.2f} & {r.baseline_mean:.2f} & "
            f"$+{r['diff']:.2f}$ [${r.ci_low:+.2f}$, ${r.ci_high:+.2f}$] & "
            f"{fmt_p(r.log10_p_wilcoxon_holm)} & {fmt_p(r.log10_p_ttest_holm)} \\\\")
    with open(os.path.join(FRAG, "paired_baseline_rows.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")

    # Paired wavelet table (LARA minus best mean-removed wavelet).
    wdf = pd.read_csv(os.path.join(CMP, "paired_lara_vs_wavelet_fulltest.csv"))
    wdf = wdf[wdf["metric"] == "snr"].set_index("cr")
    rows = []
    for c in CRS:
        r = wdf.loc[c]
        # wdf diff is wavelet - lara; table reports LARA - wavelet as negative.
        d = -r["diff"]
        lo, hi = -r["ci_high"], -r["ci_low"]
        rows.append(
            f"{c} & {r.lara_mean:.2f} & {r.wavelet_mean:.2f} & "
            f"${d:+.2f}$ [${lo:+.2f}$, ${hi:+.2f}$] & "
            f"{fmt_p(r.log10_p_wilcoxon_holm)} & {fmt_p(r.log10_p_ttest_holm)} \\\\")
    with open(os.path.join(FRAG, "paired_wavelet_rows.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")

    print("wrote fragments to", FRAG)
    for name in ("table1_low.tex", "table1_high.tex", "table2_rows.tex",
                 "paired_baseline_rows.tex", "paired_wavelet_rows.tex"):
        print("=" * 20, name)
        print(open(os.path.join(FRAG, name), encoding="utf-8").read())


if __name__ == "__main__":
    main()

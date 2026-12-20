"""Full-test (2,509-trace) tables and paired statistics for the R3 reframing.

Inputs:
- outputs/base_full_test/base_full_test_summary.csv and _per_trace.csv
- outputs/wavelet_mean_removed_summary.csv and _per_trace.csv
- R2_C5_reproducibility/assets/model_comparison_results.csv (parameter counts)

Outputs:
- outputs/comparison/table_main_fulltest.csv
- outputs/comparison/paired_lara_vs_learned_fulltest.csv
- outputs/comparison/paired_lara_vs_wavelet_fulltest.csv
- outputs/comparison/raw_vs_meanremoved_wavelet.csv
- outputs/comparison/efficiency_fulltest.csv
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CMP = os.path.join(OUT, "comparison")
CRS = [2, 3, 5, 10, 15, 20, 30, 50, 60, 100]


def bootstrap_ci(v: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_rows(per_trace: pd.DataFrame, method_a: str, method_b: str,
                cols: dict[str, str], label_a: str, label_b: str,
                direction: str = "a_minus_b") -> list[dict]:
    """Paired tests over 2,509 traces for each CR and metric."""
    rows = []
    for cr in CRS:
        a = per_trace[(per_trace["method"] == method_a) & (per_trace["cr"] == cr)].sort_values("trace_index")
        b = per_trace[(per_trace["method"] == method_b) & (per_trace["cr"] == cr)].sort_values("trace_index")
        if len(a) != len(b) or len(a) == 0:
            continue
        for metric, src_col in cols.items():
            av = a[src_col].to_numpy()
            bv = b[src_col].to_numpy()
            d = av - bv if direction == "a_minus_b" else bv - av
            lo, hi = bootstrap_ci(d)
            try:
                pw = float(stats.wilcoxon(d).pvalue)
            except Exception:
                pw = float("nan")
            try:
                pt = float(stats.ttest_rel(av, bv).pvalue)
            except Exception:
                pt = float("nan")
            lp_w = log10_p_wilcoxon(d)
            lp_t = log10_p_ttest(av, bv)
            rows.append({
                "cr": cr, "metric": metric, "n_pairs": len(d),
                f"{label_a}_mean": float(av.mean()),
                f"{label_b}_mean": float(bv.mean()),
                "diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
                "p_wilcoxon": pw, "p_ttest": pt,
                "log10_p_wilcoxon": lp_w, "log10_p_ttest": lp_t,
                "p_wilcoxon_fmt": fmt_logp(lp_w), "p_ttest_fmt": fmt_logp(lp_t),
            })
    return rows


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj


def log10_p_ttest(av: np.ndarray, bv: np.ndarray) -> float:
    """Two-sided paired t-test log10(p), no underflow."""
    d = np.asarray(av, float) - np.asarray(bv, float)
    n = len(d)
    t = abs(d.mean() / (d.std(ddof=1) / math.sqrt(n)))
    df = n - 1
    log_sf = float(stats.t.logsf(t, df=df))
    if not np.isfinite(log_sf):
        # Asymptotic tail: sf(t) ~ f(t) * t / df for large t.
        log_c = (math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0)
                 - 0.5 * math.log(df * math.pi))
        log_f = log_c - ((df + 1) / 2.0) * math.log1p(t * t / df)
        log_sf = log_f + math.log(t) - math.log(df)
    return float((math.log(2.0) + log_sf) / math.log(10.0))


def log10_p_wilcoxon(d: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank log10(p) using normal approximation."""
    d = np.asarray(d, float)
    d = d[d != 0.0]
    n = len(d)
    if n == 0:
        return 0.0
    order = np.argsort(np.abs(d))
    ranks = np.empty(n, float)
    ranks[order] = np.arange(1, n + 1)
    abs_d = np.abs(d)
    _, inv, counts = np.unique(abs_d, return_inverse=True, return_counts=True)
    tie_corr = 0.0
    for gi, c in enumerate(counts):
        if c > 1:
            r = ranks[inv == gi].mean()
            ranks[inv == gi] = r
            tie_corr += c ** 3 - c
    w_plus = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr / 48.0
    z = (w_plus - mu) / math.sqrt(var)
    log_sf = stats.norm.logsf(abs(z))
    return float((math.log(2.0) + log_sf) / math.log(10.0))


def fmt_logp(log10p: float) -> str:
    """Format log10(p); values below 1e-300 are reported as an upper bound."""
    if not np.isfinite(log10p) or log10p < -300.0:
        return "<1e-300"
    if log10p >= 0:
        return "1.0"
    exp = int(math.floor(log10p))
    mant = 10.0 ** (log10p - exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return f"{mant:.2f}e{exp}"


def main() -> None:
    os.makedirs(CMP, exist_ok=True)
    bs = pd.read_csv(os.path.join(OUT, "base_full_test", "base_full_test_summary.csv"))
    bp = pd.read_csv(os.path.join(OUT, "base_full_test", "base_full_test_per_trace.csv"))
    ws = pd.read_csv(os.path.join(OUT, "wavelet_mean_removed_summary.csv"))
    wp = pd.read_csv(os.path.join(OUT, "wavelet_mean_removed_per_trace.csv"))
    params = pd.read_csv(os.path.join(ROOT, "R2_C5_reproducibility", "assets",
                                      "model_comparison_results.csv"))

    # Best mean-removed wavelet at each ratio (by mean SNR).
    best = (ws[ws["variant"] == "mean_sideinfo"]
            .sort_values("snr_mean", ascending=False)
            .groupby("cr").head(1).set_index("cr"))

    # Main full-test comparison table.
    main_rows = []
    for cr in CRS:
        for model in ["LARA", "GeneralizedAutoencoder", "AE_PureConcat"]:
            r = bs[(bs["model"] == model) & (bs["cr"] == cr)].iloc[0]
            main_rows.append({
                "method": model, "kind": "learned", "cr": cr, "n": int(r["n"]),
                "snr_mean": r["snr_mean"], "snr_std": r["snr_std"],
                "snr_zm_mean": r["snr_zm_mean"], "snr_zm_std": r["snr_zm_std"],
                "cc_mean": r["cc_mean"], "mse_mean": r["mse_mean"], "mae_mean": r["mae_mean"],
            })
        w = best.loc[cr]
        main_rows.append({
            "method": f"Wavelet_{w['wavelet']}_mean_sideinfo", "kind": "wavelet_mean_removed",
            "cr": cr, "n": int(w["n"]), "snr_mean": w["snr_mean"],
            "snr_std": np.nan, "snr_zm_mean": w["snr_zm_mean"], "snr_zm_std": np.nan,
            "cc_mean": w["cc_mean"], "mse_mean": w["mse_mean"], "mae_mean": w["mae_mean"],
        })
        raw = (ws[(ws["cr"] == cr) & (ws["variant"] == "raw") & (ws["wavelet"] == w["wavelet"])].iloc[0])
        main_rows.append({
            "method": f"Wavelet_{w['wavelet']}_raw", "kind": "wavelet_raw", "cr": cr,
            "n": int(raw["n"]), "snr_mean": raw["snr_mean"], "snr_std": np.nan,
            "snr_zm_mean": raw["snr_zm_mean"], "snr_zm_std": np.nan,
            "cc_mean": raw["cc_mean"], "mse_mean": raw["mse_mean"], "mae_mean": raw["mae_mean"],
        })
    table = pd.DataFrame(main_rows)
    table.to_csv(os.path.join(CMP, "table_main_fulltest.csv"), index=False)

    # Raw vs mean-removed wavelet contrast.
    rv = []
    for cr in CRS:
        w = best.loc[cr]
        raw = ws[(ws["cr"] == cr) & (ws["variant"] == "raw") & (ws["wavelet"] == w["wavelet"])].iloc[0]
        rv.append({
            "cr": cr, "wavelet": w["wavelet"],
            "snr_raw": raw["snr_mean"], "snr_mean_removed": w["snr_mean"],
            "delta_snr": w["snr_mean"] - raw["snr_mean"],
            "zm_raw": raw["snr_zm_mean"], "zm_mean_removed": w["snr_zm_mean"],
            "delta_zm": w["snr_zm_mean"] - raw["snr_zm_mean"],
            "cc_raw": raw["cc_mean"], "cc_mean_removed": w["cc_mean"],
            "delta_cc": w["cc_mean"] - raw["cc_mean"],
        })
    rvdf = pd.DataFrame(rv)
    rvdf.to_csv(os.path.join(CMP, "raw_vs_meanremoved_wavelet.csv"), index=False)

    # Build a combined per-trace frame with "method" column for paired tests.
    bp2 = bp.copy()
    bp2["method"] = bp2["model"]
    wp_mean = wp[wp["variant"] == "mean_sideinfo"].copy()

    # Best mean-removed wavelet per trace.
    wave_frames = []
    for cr in CRS:
        w = best.loc[cr, "wavelet"]
        part = wp_mean[(wp_mean["cr"] == cr) & (wp_mean["wavelet"] == w)].copy()
        part["method"] = "BestMeanRemovedWavelet"
        wave_frames.append(part)
    wave_best = pd.concat(wave_frames, ignore_index=True)
    combined = pd.concat([
        bp2[["model", "cr", "trace_index", "snr", "snr_zm", "cc", "mse", "mae"]].rename(columns={"model": "method"}),
        wave_best[["method", "cr", "trace_index", "snr", "snr_zm", "cc", "mse", "mae"]],
    ], ignore_index=True)

    metric_cols = {"snr": "snr", "snr_zm": "snr_zm", "cc": "cc"}

    # Best learned baseline per CR (higher mean SNR of GenAE / AE_PureConcat).
    learned_rows = []
    for cr in CRS:
        g = bs[(bs["model"] == "GeneralizedAutoencoder") & (bs["cr"] == cr)].iloc[0]
        a = bs[(bs["model"] == "AE_PureConcat") & (bs["cr"] == cr)].iloc[0]
        best_model = "GeneralizedAutoencoder" if g["snr_mean"] >= a["snr_mean"] else "AE_PureConcat"
        part = combined[(combined["method"] == "LARA") & (combined["cr"] == cr)].copy()
        part2 = combined[(combined["method"] == best_model) & (combined["cr"] == cr)].copy()
        for metric, col in metric_cols.items():
            av = part.sort_values("trace_index")[col].to_numpy()
            bv = part2.sort_values("trace_index")[col].to_numpy()
            d = av - bv
            lo, hi = bootstrap_ci(d)
            lp_w = log10_p_wilcoxon(d)
            lp_t = log10_p_ttest(av, bv)
            learned_rows.append({
                "cr": cr, "baseline": best_model, "metric": metric,
                "n_pairs": len(d), "lara_mean": float(av.mean()),
                "baseline_mean": float(bv.mean()), "diff": float(d.mean()),
                "ci_low": lo, "ci_high": hi,
                "p_wilcoxon": float(stats.wilcoxon(d).pvalue),
                "p_ttest": float(stats.ttest_rel(av, bv).pvalue),
                "log10_p_wilcoxon": lp_w, "log10_p_ttest": lp_t,
            })
    for metric in metric_cols:
        idx = [i for i, r in enumerate(learned_rows) if r["metric"] == metric]
        for pkey in ("log10_p_wilcoxon", "log10_p_ttest"):
            logs = np.array([learned_rows[i][pkey] for i in idx])
            order = np.argsort(logs)
            run = -np.inf
            for rank, j in enumerate(order):
                adj = min(0.0, logs[j] + math.log10(len(idx) - rank))
                run = max(run, adj)
                learned_rows[idx[j]][pkey + "_holm"] = float(run)
                learned_rows[idx[j]][pkey.replace("log10_", "") + "_holm_fmt"] = fmt_logp(float(run))
    ldf = pd.DataFrame(learned_rows)
    ldf.to_csv(os.path.join(CMP, "paired_lara_vs_learned_fulltest.csv"), index=False)

    # Wavelet minus LARA paired tests.
    wave_rows = paired_rows(combined, "BestMeanRemovedWavelet", "LARA",
                            {"snr": "snr", "snr_zm": "snr_zm", "cc": "cc"},
                            "wavelet", "lara", direction="a_minus_b")
    for metric in metric_cols:
        idx = [i for i, r in enumerate(wave_rows) if r["metric"] == metric]
        for pkey in ("log10_p_wilcoxon", "log10_p_ttest"):
            logs = np.array([wave_rows[i][pkey] for i in idx])
            order = np.argsort(logs)
            run = -np.inf
            for rank, j in enumerate(order):
                adj = min(0.0, logs[j] + math.log10(len(idx) - rank))
                run = max(run, adj)
                wave_rows[idx[j]][pkey + "_holm"] = float(run)
                wave_rows[idx[j]][pkey.replace("log10_", "") + "_holm_fmt"] = fmt_logp(float(run))
    wdf = pd.DataFrame(wave_rows)
    wdf.to_csv(os.path.join(CMP, "paired_lara_vs_wavelet_fulltest.csv"), index=False)

    # Efficiency: mean SNR / mean parameters (millions), on full test.
    param_map = {
        "LARA": params[params["Model"] == "LARA"].set_index("CR")["Parameter_Count"].to_dict(),
        "GeneralizedAutoencoder": params[params["Model"] == "GeneralizedAutoencoder"].set_index("CR")["Parameter_Count"].to_dict(),
        "AE_PureConcat": params[params["Model"] == "AE_PureConcat"].set_index("CR")["Parameter_Count"].to_dict(),
    }
    eff_rows = []
    for model in ["LARA", "GeneralizedAutoencoder", "AE_PureConcat"]:
        sub = bs[(bs["model"] == model) & (bs["cr"].isin(CRS))].sort_values("cr")
        mean_snr = sub["snr_mean"].mean()
        mean_params = np.mean([param_map[model][int(cr)] for cr in CRS])
        eff_rows.append({
            "model": model, "mean_snr_db": float(mean_snr),
            "mean_params_millions": float(mean_params / 1e6),
            "snr_per_million_params": float(mean_snr / (mean_params / 1e6)),
            "mean_snr_zm_db": float(sub["snr_zm_mean"].mean()),
        })
    eff = pd.DataFrame(eff_rows)
    eff.to_csv(os.path.join(CMP, "efficiency_fulltest.csv"), index=False)

    # Print key summaries.
    print("Main full-test table (rounded):")
    print(table.pivot_table(index=["method"], columns="cr",
                            values=["snr_mean", "snr_zm_mean", "cc_mean"]).round(3).to_string())
    print("\nRaw vs mean-removed wavelet:")
    print(rvdf.round(2).to_string(index=False))
    print("\nEfficiency:")
    print(eff.round(2).to_string(index=False))
    print("\nPaired LARA - best learned (SNR only):")
    print(ldf[ldf.metric == "snr"][["cr", "baseline", "diff", "ci_low", "ci_high",
                                     "p_wilcoxon_holm_fmt", "p_ttest_holm_fmt"]].round(4).to_string(index=False))
    print("\nPaired wavelet - LARA (SNR only):")
    print(wdf[wdf.metric == "snr"][["cr", "diff", "ci_low", "ci_high",
                                    "p_wilcoxon_holm_fmt", "p_ttest_holm_fmt"]].round(4).to_string(index=False))
    print("\nPaired wavelet - LARA (CC only):")
    print(wdf[wdf.metric == "cc"][["cr", "diff", "ci_low", "ci_high",
                                   "p_wilcoxon_holm_fmt", "p_ttest_holm_fmt"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

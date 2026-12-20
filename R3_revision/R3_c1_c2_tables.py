"""Analyse full-test C1 component-removal and C2 unified-budget evaluations.

Reads the outputs of ``R3_eval_c1_c2_full.py`` and writes:
- c1_full_results_enriched.csv (adds parameter counts, FLOPs)
- c2_full_results_enriched.csv (adds parameter counts, FLOPs and published baselines)
- paired_c1_removals_fulltest.csv (each removal minus Full LARA)
- paired_c2_unified_fulltest.csv (unified minus published baseline; unified minus LARA)
- summary printout for updating the manuscript.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "outputs")
C1C2 = os.path.join(OUT, "c1_c2_fulltest")

sys.path.insert(0, HERE)
from R3_full_test_tables import (  # noqa: E402
    bootstrap_ci, fmt_logp, log10_p_ttest, log10_p_wilcoxon,
)


def paired_test(av: np.ndarray, bv: np.ndarray) -> dict:
    d = av - bv
    lo, hi = bootstrap_ci(d)
    try:
        pw = float(stats.wilcoxon(d).pvalue)
    except Exception:
        pw = float("nan")
    try:
        pt = float(stats.ttest_rel(av, bv).pvalue)
    except Exception:
        pt = float("nan")
    return {
        "n_pairs": len(d), "a_mean": float(av.mean()), "b_mean": float(bv.mean()),
        "diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
        "p_wilcoxon": pw, "p_ttest": pt,
        "log10_p_wilcoxon": log10_p_wilcoxon(d),
        "log10_p_ttest": log10_p_ttest(av, bv),
    }


def holm_by_metric(df: pd.DataFrame, metric_col: str = "metric") -> pd.DataFrame:
    df = df.copy()
    for metric in df[metric_col].unique():
        idx = df.index[df[metric_col] == metric]
        for pkey in ("log10_p_wilcoxon", "log10_p_ttest"):
            logs = df.loc[idx, pkey].to_numpy(float)
            # Use scipy Holm on p-values where representable; for very small
            # log p-values apply Holm directly on the log scale.
            order = np.argsort(logs)
            run = -np.inf
            out = np.empty(len(idx))
            for rank, j in enumerate(order):
                adj = min(0.0, logs[j] + math.log10(len(idx) - rank))
                run = max(run, adj)
                out[j] = run
            df.loc[idx, pkey + "_holm"] = out
            df.loc[idx, pkey.replace("log10_", "") + "_holm_fmt"] = [
                fmt_logp(v) for v in out
            ]
    return df


def main() -> None:
    c1 = pd.read_csv(os.path.join(C1C2, "c1_full_results.csv"))
    c1pt = pd.read_csv(os.path.join(C1C2, "c1_full_per_trace.csv.gz"))
    c1_old = pd.read_csv(os.path.join(ROOT, "Final GPU Run", "R2_C1_ablation",
                                      "outputs", "ablation_results.csv"))
    cost = (c1_old[["arm", "cr", "params", "encoder_flops", "decoder_flops", "total_flops"]]
            .drop_duplicates(["arm", "cr"]))
    c1 = c1.merge(cost, on=["arm", "cr"], how="left", validate="many_to_one")
    assert c1["params"].notna().all()
    c1["params_m"] = c1["params"] / 1e6
    c1["total_flops_m"] = c1["total_flops"] / 1e6
    c1.to_csv(os.path.join(C1C2, "c1_full_results_enriched.csv"), index=False)

    print("=== C1 full-test summary ===")
    for arm in c1["arm"].unique():
        sub = c1[c1["arm"] == arm]
        print(f"\n{arm}")
        print(sub[["cr", "n", "snr_mean", "snr_std", "snr_zm_mean", "cc_mean",
                   "params_m", "total_flops_m"]].round(3).to_string(index=False))

    # Paired C1 removals minus the same-recipe Full LARA run at each shared CR.
    # The Full arm has no CR=60 checkpoint; at CR=60 the reference is the
    # published LARA checkpoint evaluated on the same traces (clearly noted).
    pub_lara_pt = pd.read_csv(os.path.join(OUT, "base_full_test",
                                            "base_full_test_per_trace.csv"))
    pub_lara_pt = pub_lara_pt[pub_lara_pt["model"] == "LARA"]
    rows = []
    for arm in [a for a in c1["arm"].unique() if a != "Full_LARA"]:
        for cr in sorted(c1[c1["arm"] == arm]["cr"].unique()):
            a = c1pt[(c1pt["arm"] == arm) & (c1pt["cr"] == cr)].sort_values("trace_index")
            b = c1pt[(c1pt["arm"] == "Full_LARA") & (c1pt["cr"] == cr)].sort_values("trace_index")
            ref_source = "same_ablation_full_arm"
            if len(b) == 0:
                b = pub_lara_pt[pub_lara_pt["cr"] == cr].sort_values("trace_index")
                ref_source = "published_LARA_CR60"
            for metric in ("snr", "snr_zm", "cc"):
                res = paired_test(a[metric].to_numpy(), b[metric].to_numpy())
                rows.append({"arm": arm, "cr": cr, "reference": ref_source,
                             "metric": metric, **res})
    c1p = holm_by_metric(pd.DataFrame(rows))
    c1p.to_csv(os.path.join(C1C2, "paired_c1_removals_fulltest.csv"), index=False)
    print("\n=== C1 paired removals minus Full LARA (Holm across 21 arm x CR per metric) ===")
    for metric in ("snr", "snr_zm", "cc"):
        print(f"\n-- {metric}")
        print(c1p[c1p["metric"] == metric][
            ["arm", "cr", "diff", "ci_low", "ci_high", "p_wilcoxon_holm_fmt",
             "p_ttest_holm_fmt"]].round(4).to_string(index=False))

    # C2 unified budget.
    c2 = pd.read_csv(os.path.join(C1C2, "c2_full_results.csv"))
    c2pt = pd.read_csv(os.path.join(C1C2, "c2_full_per_trace.csv.gz"))
    c2_old = pd.read_csv(os.path.join(ROOT, "Final GPU Run", "R2_C2_training_budget",
                                      "outputs", "unified_budget_results.csv"))
    c2cost = (c2_old[["model", "cr", "params", "total_flops"]]
              .drop_duplicates(["model", "cr"]))
    c2 = c2.merge(c2cost, on=["model", "cr"], how="left", validate="many_to_one")
    assert c2["params"].notna().all()
    c2["params_m"] = c2["params"] / 1e6
    c2["total_flops_m"] = c2["total_flops"] / 1e6

    bs = pd.read_csv(os.path.join(OUT, "base_full_test", "base_full_test_summary.csv"))
    bp = pd.read_csv(os.path.join(OUT, "base_full_test", "base_full_test_per_trace.csv"))
    c2 = c2.merge(
        bs[["model", "cr", "snr_mean", "snr_zm_mean", "cc_mean"]]
          .rename(columns={"snr_mean": "published_snr_mean",
                           "snr_zm_mean": "published_snr_zm_mean",
                           "cc_mean": "published_cc_mean"}),
        on=["model", "cr"], how="left", validate="many_to_one")
    c2["delta_snr_vs_published_full"] = c2["snr_mean"] - c2["published_snr_mean"]
    c2["delta_zm_vs_published_full"] = c2["snr_zm_mean"] - c2["published_snr_zm_mean"]
    c2["delta_cc_vs_published_full"] = c2["cc_mean"] - c2["published_cc_mean"]
    c2.to_csv(os.path.join(C1C2, "c2_full_results_enriched.csv"), index=False)

    print("\n=== C2 unified full-test summary ===")
    print(c2[["model", "cr", "snr_mean", "snr_zm_mean", "cc_mean",
              "published_snr_mean", "published_snr_zm_mean", "published_cc_mean",
              "delta_snr_vs_published_full", "delta_zm_vs_published_full",
              "delta_cc_vs_published_full", "params_m", "total_flops_m"]]
          .round(3).to_string(index=False))

    # Paired tests: unified minus published same baseline; unified minus LARA.
    rows = []
    lara = bp[bp["model"] == "LARA"]
    for _, r in c2.iterrows():
        model, cr = r["model"], int(r["cr"])
        u = c2pt[(c2pt["model"] == model) & (c2pt["cr"] == cr)].sort_values("trace_index")
        p = bp[(bp["model"] == model) & (bp["cr"] == cr)].sort_values("trace_index")
        l = lara[lara["cr"] == cr].sort_values("trace_index")
        for metric in ("snr", "snr_zm", "cc"):
            for label, other in (("unified_minus_published", p),
                                 ("unified_minus_LARA", l)):
                res = paired_test(u[metric].to_numpy(), other[metric].to_numpy())
                rows.append({"model": model, "cr": cr, "metric": metric,
                             "comparison": label, **res})
    c2p = holm_by_metric(pd.DataFrame(rows))
    c2p.to_csv(os.path.join(C1C2, "paired_c2_unified_fulltest.csv"), index=False)
    print("\n=== C2 paired unified minus published / LARA (Holm within each comparison, metric) ===")
    for metric in ("snr", "snr_zm", "cc"):
        print(f"\n-- {metric}")
        print(c2p[c2p["metric"] == metric][
            ["model", "cr", "comparison", "diff", "ci_low", "ci_high",
             "p_wilcoxon_holm_fmt", "p_ttest_holm_fmt"]].round(4).to_string(index=False))

    # Joint table: LARA published and unified/published baselines.
    print("\n=== C2 table values (SNR / zmSNR / CC) ===")
    for cr in sorted(c2["cr"].unique()):
        lara_row = bs[(bs["model"] == "LARA") & (bs["cr"] == cr)].iloc[0]
        print(f"CR={cr}: LARA {lara_row['snr_mean']:.2f} / {lara_row['snr_zm_mean']:.2f} / {lara_row['cc_mean']:.3f}")
        for model in ("GeneralizedAutoencoder", "AE_PureConcat"):
            pub = bs[(bs["model"] == model) & (bs["cr"] == cr)].iloc[0]
            uni = c2[(c2["model"] == model) & (c2["cr"] == cr)].iloc[0]
            print(f"  {model}: pub {pub['snr_mean']:.2f} / {pub['snr_zm_mean']:.2f} / {pub['cc_mean']:.3f}; "
                  f"uni {uni['snr_mean']:.2f} / {uni['snr_zm_mean']:.2f} / {uni['cc_mean']:.3f}")


if __name__ == "__main__":
    main()

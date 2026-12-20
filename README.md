# LARA — Seismic Waveform Compression (revision 3)

Reference code, split files, checkpoints, and evaluation outputs for the
Scientific Reports manuscript **"Seismic Waveform Compression Using a Light
Attention-Enhanced Residual Autoencoder"** (LARA).

This repository accompanies the revision of 20 December 2026. Earlier v2
notebooks and result files are retained for provenance under `legacy_v2/` and
should not be used for current numbers.

Archived code releases: an earlier release (v2.0.0) is archived in Zenodo
under concept DOI
[10.5281/zenodo.20172321](https://doi.org/10.5281/zenodo.20172321). A
revision-3 Zenodo version has not yet been deposited. The revision-3
artefacts described below are distributed in GitHub release `v3.0.0`.

## What is in revision 3

The previous release contained a single 200-trace evaluation of the ablation
and codec controls and reported only raw SNR for the nominal comparison. The
current revision adds:

- Full-test evaluation on all **2,509 held-out STEAD test traces** of the three
  learned models, the best mean-removed wavelet, and the raw/mean-removed
  wavelet control at all ten nominal ratios (CR = 2, 3, 5, 10, 15, 20, 30, 50,
  60, 100).
- **Zero-mean SNR** and Pearson correlation coefficient (CC) beside raw SNR.
  Raw SNR on min–max-normalised traces is sensitive to the positive offset;
  zero-mean SNR and CC remove it.
- Full-test (2,509 traces) evaluation of the fixed-capacity component-removal
  ablation (27 checkpoints: six ratios for four arms and three high ratios for
  the third-block arm) and the unified-training-budget control (10 checkpoints
  at CR = 2, 10, 20, 50, 100).
- Full-test paired Wilcoxon, paired t, bootstrap-CI, and efficiency summaries.
- Archived trained checkpoints (67 files; see below) and SHA-256 manifests.

The loss-function ablation and the measured-rate controls remain on the first
200 held-out traces; all captions and scripts mark this explicitly.

## Main full-test results

Mean SNR / zero-mean SNR (dB) / correlation coefficient on all 2,509 test
traces for the published LARA checkpoints and the best mean-removed wavelet
(SYM8 for CR ≤ 20, DB4 for CR ≥ 30, with the per-trace mean stored as 32-bit
side information):

| CR | LARA SNR / zmSNR / CC | Mean-removed wavelet SNR / zmSNR / CC |
|---:|---|---|
| 2 | 39.70 / 24.64 / 0.9947 | 61.34 / 46.21 / 0.9997 |
| 5 | 31.28 / 16.15 / 0.9604 | 37.62 / 22.49 / 0.9916 |
| 10 | 23.19 / 8.06 / 0.8667 | 28.85 / 13.71 / 0.9656 |
| 20 | 19.13 / 4.02 / 0.7236 | 23.80 / 8.65 / 0.9103 |
| 50 | 16.71 / 1.56 / 0.4885 | 20.03 / 4.89 / 0.7984 |
| 100 | 16.07 / 0.93 / 0.3741 | 18.32 / 3.17 / 0.6942 |

Key interpretation:

1. The mean-removed wavelet is more accurate than LARA at every nominal ratio
   (by 2.24–21.64 dB across all ten ratios; `R3_revision/outputs/comparison/`).
2. The apparent collapse of the raw wavelet at CR ≥ 50 is a min–max
   normalisation artefact: removing the mean and restoring it from 32 bits
   removes the collapse (`wavelet_mean_removed_summary.csv`).
3. LARA is the highest-SNR learned model in the evaluated runs at all ten
   ratios (by 0.26–2.49 dB over the best other learned model) and the most
   parameter-efficient overall (23.75 mean SNR and 13.4 dB per million
   parameters). However, the 0.26–0.28 dB margins at CR = 50–100 are no larger
   than the 0.28 dB difference between the published LARA run and a separate
   same-recipe LARA run (`R3_revision/outputs/c1_c2_fulltest/`), so high-ratio
   learned-model rankings are **not** claimed as seed-robust.
4. Component-removal effects are ratio-specific. At CR = 100 no single removal
   is materially worse than full LARA; removing attention is 0.16 dB higher in
   SNR, and removing the third block lowers parameters from 0.681 M to 0.331 M
   and FLOPs from 295.1 M to 233.5 M without accuracy loss. At CR = 50 every
   single removal is below full LARA (residual −0.27 dB, attention −0.22 dB,
   filled bottleneck −0.40 dB, third block −0.31 dB).
5. The unified-budget control keeps LARA above both retrained baselines at
   CR = 2, 10, 20, 50, 100, but the 0.25 and 0.28 dB margins at CR = 50 and 100
   are within the observed run-to-run difference.

Limitations: no multi-seed training was performed; no CR = 30 run exists for
the component-removal or unified-budget controls; the external TXED, INSTANCE
and DAS runs retain aggregate raw SNR and CC but not per-trace reconstructions,
so zero-mean SNR could not be recomputed for them.

## Repository layout

```
.
├── R3_revision/
│   ├── R3_*.py                     # full-test evaluation and table scripts
│   └── outputs/
│       ├── base_full_test/         # learned models, 2,509 traces
│       ├── base_full_metrics/      # same plus SSIM, PSNR, MSE, MAE
│       ├── c1_c2_fulltest/         # component-removal and unified-budget results
│       ├── comparison/             # paired tests and efficiency summaries
│       ├── wavelet_mean_removed_summary.csv
│       ├── wavelet_mean_removed_per_trace.csv.gz
│       └── ...
├── splits/                         # exact seed-42 train/val/test name lists
│   └── evaluation_trace_indices.csv # all 2,509 test indices + control_200 flag
├── LARA_revision_v3.0.0_checkpoint_manifest.csv
├── build_checkpoint_archive.py     # regenerates the checkpoint archive/manifest
├── legacy_v2/                      # previous notebooks/results, for provenance only
├── requirements.txt
└── LICENSE
```

The evaluation scripts in `R3_revision/` read from a local workspace layout
with the original STEAD HDF5 file at `D:\STEAD\merged.hdf5` and the original
checkpoint/result folders (`R2_C1_ablation/`, `Final GPU Run/`). They are
provided as the exact scripts used for the revision outputs; adapt the path
constants at the top of each script for other machines.

## Checkpoints

The 67 checkpoints are distributed as a release asset:

`LARA_revision_v3.0.0_checkpoints.zip` (850,432,018 bytes; SHA-256
`4608ea11115b89e4d74d48b7b0af09ebe401a81cc460b9120284c6519edc4cf4`), attached to GitHub release
`v3.0.0`, with per-file SHA-256 hashes in
`LARA_revision_v3.0.0_checkpoint_manifest.csv` (SHA-256
`bb274685f130436edd41bc97cbf8538185b2e25ed9707c622c12bcba660dc969`).

| Group | Count | Contents |
|---|---:|---|
| `base_published/` | 30 | Published LARA (10), Generalized Autoencoder (10), AE_PureConcat (10) |
| `component_removal_single_runs/` | 27 | Full LARA + four removals (CR = 2, 5, 10, 20, 50, 100) and third-block removal (CR = 50, 60, 100) |
| `unified_budget_single_runs/` | 10 | Two baselines retrained with the LARA recipe at CR = 2, 10, 20, 50, 100 |

The component-removal full LARA arm is a separate same-recipe training run, not
the published LARA checkpoint. High-ratio LARA checkpoints contain many
subnormal float32 weights; CPU evaluation should enable flush-to-zero
(`torch.set_flush_denormal(True)`) to avoid pathological slowdowns.

## Data

- **STEAD**: <https://github.com/smousavi05/STEAD>
- **TXED**: <https://doi.org/10.1785/0220230327>
- **INSTANCE**: <https://doi.org/10.5194/essd-13-5509-2021>
- **Utah FORGE DAS**: <https://doi.org/10.1785/0220220117>

Raw waveforms are not redistributed in this repository. `splits/` provides the
exact trace-name partitions used for the published run.

## License

MIT License. See `LICENSE`.

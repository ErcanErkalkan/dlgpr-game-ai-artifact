# RB-DLGPR v1.4.0

**Archived software and data** · [Zenodo v1.4.0](https://doi.org/10.5281/zenodo.25651030) · [Archived commit](https://github.com/ErcanErkalkan/dlgpr-game-ai-artifact/commit/93b8285832f43b237f416dbcc479e838551a7d9b)

Research software and simulation data for *Anytime Hybrid Policy Search under Variable CPU Latency: Policy Quality, Utilization, and Deadline Overruns* by Ercan Erkalkan, Marmara University.

This branch preserves the R4 experiment with 8,450 primary and 720 pre-locked secondary runs. The 496,400 interval records include 216,000 timed intervals on one workstation. R5 adds exploratory analyses. The earlier v0.6.0 archive has different experiments and its DOI does not identify this version.

## Recompute the reported statistics

Use Python 3.12 with NumPy and SciPy. See README_REPRODUCIBILITY.md for the original environment. Work in a fresh copy. From this directory run

```sh
python unpack.py
python -m zipfile -e experiment_inputs.zip .
python analysis/analyze_r4.py --work-root .
python analysis/verify_dual_path_T10.py --work-root .
python revision/analysis/risk.py data
python revision/analysis/compare_ppo_a2c.py .
```

The first analysis regenerates analysis/r4_statistics.json. The independent verification checks 49 statistical families. The last two commands regenerate the per-cell risk diagnostics and the 27 selected PPO/A2C comparisons using their original multiplicity adjustments. They are outside the original protocol.

## Scope

The experiment ZIP is distributed in four parts. The experiment archive contains raw interval logs, run summaries, protocol, environment lock, hardware description and reference statistics. The SHA-256 checksum of the reconstructed ZIP is 8bb2864ba73167b6848cb332692c0f7520949b8335721103b6f77bf72ef5377d.

The code_v1_4_0 tree preserves the original experimental sources, including an older README referring to R3. Use this top-level guide for this version. Tests and scripts for journal packaging require private manuscript files and audit records excluded from the public distribution. CPU timings depend on hardware and load. A late computation can leave an earlier policy ready for use.

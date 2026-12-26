# RB-DLGPR v1.3.0 (R3) — Portable Reproducibility Package

This repository implements the verified `v1.3.0` (R3) software, acceptance test suite (`T01`–`T11`), dated local experimental protocol, dual-path statistical analysis, and manuscript build pipeline for:

> **Anytime Hybrid Policy Search under Variable CPU Latency: Policy Quality, Utilization, and Deadline Overruns**

## Fresh Virtual Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install swig numpy scipy pandas matplotlib psutil pytest gymnasium minigrid
pip install --no-build-isolation box2d-py==2.3.8
```

## Portable CLI (`python -m pipeline`)

Run from `code_v1_3_0/` (or set `PYTHONPATH=code_v1_3_0`):

```bash
# 1. Verify inputs & run all acceptance tests (T01-T09)
python -m pipeline verify-inputs
python -m pipeline test

# 2. Run pilot-only native CPU calibration & lock dated local protocol
python -m pipeline pilot --pin-cpu 0
python -m pipeline lock

# 3. Execute Account A parallel blocks (never concurrently with Account B!)
python -m pipeline run --block E6 --workers 6
python -m pipeline run --block E8 --workers 6
python -m pipeline run --block E3 --workers 6
python -m pipeline run --block E1_DOORKEY --workers 6

# 4. Execute Account B pinned single-core blocks (strictly --workers 1, zero concurrent load)
python -m pipeline run --block E5_50ms --workers 1 --pin-cpu 0
python -m pipeline run --block E7 --workers 1 --pin-cpu 0
python -m pipeline run --block E5_25ms --workers 1 --pin-cpu 0
python -m pipeline run --block E5_100ms --workers 1 --pin-cpu 0

# 5. Dual-path statistical analysis (T10), LaTeX build, packaging, and clean-room audit (T11)
python -m pipeline analyze
python ../analysis/verify_dual_path_T10.py --work-root ..
python ../analysis/generate_tables_and_figs_r3.py --work-root ..
python -m pipeline build
python -m pipeline package
python -m pipeline audit
```

## Notes on Reproducibility
- **Account A (rollout-budgeted) runs** are deterministic given identical Python/NumPy/Gymnasium/Box2D/MiniGrid versions.
- **Account B (real-CPU wall-clock) runs** exhibit natural physical timing variability across hardware architectures and OS states; re-running `analyze` and `verify_dual_path_T10.py` on the archived raw `data/*_intervals.jsonl.gz` traces reproduces every table, statistic, and figure identically.

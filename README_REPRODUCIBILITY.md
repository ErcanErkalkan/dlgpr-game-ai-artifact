# RB-DLGPR (`v1.4.0`) — Clean-Room Reproducibility Guide

This guide reproduces the acceptance tests (`T01`–`T19`), native pilot calibration, dual-path statistical analysis from compressed raw interval logs, LaTeX tables and vector figures, PDF builds, non-circular distribution archives, and the clean-room audit (`T11`/`T17`–`T19`) from the distributed files alone, with zero dependency on external caches or machine-specific paths.

## 1. Exact Pinned Software Environment
- **Python:** `3.12.13`
- **Pinned packages** (exact versions recorded in `audit/environment.lock`):
  - `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.2`, `matplotlib==3.11.2`
  - `gymnasium==1.4.0`, `minigrid==3.3.0`, `box2d-py==2.3.8`, `pygame-ce==2.5.9`
  - `pytest==9.2.0`, `psutil==7.2.2`, `pypdf==7.4.2`, `pymupdf==2.3`
- **LaTeX toolchain** (for PDF compilation only): `pdflatex`, `bibtex` (MiKTeX or TeX Live with `elsarticle`, `amsmath`, `booktabs`, `longtable`, `algorithm`, `algpseudocode`, `hyperref`, `xcolor`).

## 2. Clean Virtual Environment Setup

### Windows PowerShell 5.1
```powershell
python -m venv .venv_r4
.\.venv_r4\Scripts\Activate.ps1
pip install --upgrade pip setuptools wheel swig==4.5.1
pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 matplotlib==3.11.2 gymnasium==1.4.0 minigrid==3.3.0 pygame-ce==2.5.9 pytest==9.2.0 psutil==7.2.2 pypdf==7.4.2 pymupdf==2.3
pip install --no-build-isolation box2d-py==2.3.8
$env:PYTHONPATH = (Resolve-Path "code_v1_4_0").Path
```

### Linux / macOS (POSIX)
```bash
python3.12 -m venv .venv_r4
source .venv_r4/bin/activate
pip install --upgrade pip setuptools wheel swig==4.5.1
pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 matplotlib==3.11.2 gymnasium==1.4.0 minigrid==3.3.0 pygame-ce==2.5.9 pytest==9.2.0 psutil==7.2.2 pypdf==7.4.2 pymupdf==2.3
pip install --no-build-isolation box2d-py==2.3.8
export PYTHONPATH="$(pwd)/code_v1_4_0"
```

## 3. Acceptance Test Suite (`T01`–`T19`) and Small Real Pilot

### Windows PowerShell 5.1
```powershell
python -m pipeline --work-root . --code-root code_v1_4_0 test
python -m pipeline --work-root . --code-root code_v1_4_0 pilot --pin-cpu 0
```

### Linux / macOS (POSIX)
```bash
python -m pipeline --work-root . --code-root code_v1_4_0 test
python -m pipeline --work-root . --code-root code_v1_4_0 pilot --pin-cpu 0
```

## 4. Reproducing All Statistics, Dual-Path Verification (`T10`/`T19`), Figures, and Tables from Raw Data
Compressed raw interval traces (`data/*_intervals.jsonl.gz`) and run summaries (`data/*_summary.jsonl`) are included in `R4_reproducibility_package.zip`. To regenerate every statistic, verify dual-path equality within `1e-9`, and rebuild all LaTeX macros, tables, and vector PDF figures without using any cached statistics:

### Windows PowerShell 5.1
```powershell
Remove-Item -ErrorAction SilentlyContinue analysis\r4_statistics.json, audit\t10_dual_path_report.json
python analysis\analyze_r4.py --work-root .
python analysis\verify_dual_path_T10.py --work-root .
python analysis\generate_tables_and_figs_r4.py --work-root .
```

### Linux / macOS (POSIX)
```bash
rm -f analysis/r4_statistics.json audit/t10_dual_path_report.json
python analysis/analyze_r4.py --work-root .
python analysis/verify_dual_path_T10.py --work-root .
python analysis/generate_tables_and_figs_r4.py --work-root .
```

## 5. Re-Running Any Individual Experiment Block (Optional Full Training Reproduction)
Do **not** run Account A (parallel rollout-cap) blocks concurrently with Account B (pinned single-core wall-clock) blocks.
- **Account A blocks** (`E1`, `E1_TIGHT`, `E6`, `E8`, `E3`, `E1_DOORKEY`, `E8_EXACT_SPEND`, `E1_TIGHT_K1_FEAS`):
  ```bash
  python -m pipeline --work-root . --code-root code_v1_4_0 run --block E6 --workers 5 --cache-root ./tmp_runs
  ```
- **Account B blocks** (`E5_50ms`, `E5_25ms`, `E5_100ms`, `E5_EWMA`, `E7`, `E7_ABS_LOAD`), pinned single-core with zero concurrent load:
  ```bash
  python -m pipeline --work-root . --code-root code_v1_4_0 run --block E5_50ms --workers 1 --pin-cpu 0 --cache-root ./tmp_runs
  ```
- Interrupted runs can be safely resumed with `resume` using the exact same `--cache-root` without duplicate rows or altered canonical outputs.

## 6. Compiling PDFs, Packaging Archives (`T17`), and Running Clean-Room Audit (`T11`/`T18`/`T19`)
```bash
python analysis/build_manuscript_r4.py --work-root .
python analysis/package_r4.py --work-root .
python analysis/audit_r4.py --work-root .
```
Verify final SHA-256 checksums against `dist/SHA256SUMS.txt` (`Get-FileHash` on Windows PowerShell or `sha256sum -c dist/SHA256SUMS.txt` on POSIX).

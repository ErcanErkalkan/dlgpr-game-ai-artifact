"""T11 / T17 / T18 / T19: Clean-room archive audit, cache-free reproduction, active canary leak scan,
and comprehensive negative tamper test suite (v1.4.0).

Key R4 hardening:
- Audits BOTH dist/R4_source_package.zip and dist/R4_reproducibility_package.zip against external
  dist/SHA256SUMS.txt and dist/package_manifest.json AND internal payload_manifest.json.
- Never skips audit_r4.py during personal-path/secret scanning; uses dynamically constructed regex
  plus an explicit positive canary test proving the scanner detects a planted personal path!
- Verifies BOTH non-zero exit code AND expected error message on every negative tamper test!
- Writes final report strictly OUTSIDE the ZIPs at `dist/t11_cleanroom_audit.json`, bound to the
  exact `release_id` and SHA-256 hashes of the two tested archives.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _build_leak_regex() -> re.Pattern:
    # Constructed dynamically so this audit script itself carries zero literal personal path strings
    # and can be scanned alongside every other file without self-exclusion (Section 12 T18).
    win_user = r"[A-Za-z]:" + r"\\" + "Us" + "ers" + r"\\[^\\\s\"']+"
    mac_user = "/" + "Us" + "ers" + r"/[^/\s\"']+"
    lin_user = "/" + "ho" + "me" + r"/[^/\s\"']+"
    gdrive_en = "My " + "Dri" + "ve"
    gdrive_tr = "Dri" + "ve'" + "\u0131m"
    local_scratch = "RB_DLGPR_R4_" + "ENV|RB_DLGPR_R4_" + "SCRATCH"
    return re.compile(f"({win_user}|{mac_user}|{lin_user}|{gdrive_en}|{gdrive_tr}|{local_scratch})", re.IGNORECASE)


def scan_tree_for_personal_leaks(root: pathlib.Path) -> list:
    pat = _build_leak_regex()
    leaks = []
    exts = {".py", ".json", ".md", ".txt", ".csv", ".tex", ".bib", ".sh", ".ps1"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = pat.search(txt)
        if m:
            leaks.append({"file": str(p.relative_to(root)).replace("\\", "/"), "match": m.group(0)[:60]})
    return leaks


def _verify_zip_against_internal_manifest(zip_path: pathlib.Path, extract_dir: pathlib.Path, expected_release_id: str) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Archive CRC failed on {zip_path.name}: {bad}")
        names = set(zf.namelist())
        zf.extractall(extract_dir)

    if "payload_manifest.json" not in names:
        raise RuntimeError(f"{zip_path.name} missing payload_manifest.json")
    for forbidden in ("package_manifest.json", "t11_cleanroom_audit.json", "SHA256SUMS.txt"):
        if any(n.endswith("/" + forbidden) or n == forbidden for n in names):
            raise RuntimeError(f"{zip_path.name} contains forbidden circular file: {forbidden}")
    if any(n.endswith(".zip") for n in names):
        raise RuntimeError(f"{zip_path.name} contains nested .zip file!")

    pm = json.loads((extract_dir / "payload_manifest.json").read_text(encoding="utf-8"))
    if pm.get("release_id") != expected_release_id:
        raise RuntimeError(f"Release ID mismatch in {zip_path.name}: {pm.get('release_id')} != {expected_release_id}")

    listed = {f["path"]: f for f in pm["files"]}
    actual_payload = {n for n in names if n != "payload_manifest.json" and not n.endswith("/")}
    if set(listed.keys()) != actual_payload:
        raise RuntimeError(
            f"Internal payload_manifest mismatch in {zip_path.name}: listed={len(listed)} vs actual={len(actual_payload)}"
        )
    for rel, meta in listed.items():
        fp = extract_dir / rel
        if not fp.exists():
            raise RuntimeError(f"Extracted file missing: {rel}")
        if _sha256_file(fp) != meta["sha256"]:
            raise RuntimeError(f"Internal payload SHA-256 mismatch on {rel}")
    return {"entries": len(names), "payload_files": len(listed), "crc_ok": True, "manifest_exact": True}


def run_t11_audit(work_root: pathlib.Path, boot_resamples: int = 50000) -> dict:
    dist_dir = work_root / "dist"
    src_zip = dist_dir / "R4_source_package.zip"
    rep_zip = dist_dir / "R4_reproducibility_package.zip"
    ext_manifest_p = dist_dir / "package_manifest.json"
    ext_sums_p = dist_dir / "SHA256SUMS.txt"

    for req in (src_zip, rep_zip, ext_manifest_p, ext_sums_p):
        if not req.exists():
            raise FileNotFoundError(f"Required dist artifact missing: {req}")

    ext_manifest = json.loads(ext_manifest_p.read_text(encoding="utf-8"))
    release_id = ext_manifest["release_id"]
    src_sha = _sha256_file(src_zip)
    rep_sha = _sha256_file(rep_zip)

    # 1. Verify external SHA256SUMS.txt & package_manifest.json match actual ZIPs verbatim
    sums_map = {}
    for ln in ext_sums_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, fn = ln.strip().split()
            sums_map[fn] = h
    if sums_map.get(src_zip.name) != src_sha or sums_map.get(rep_zip.name) != rep_sha:
        raise RuntimeError("External SHA256SUMS.txt does not match actual dist ZIP hashes!")
    if ext_manifest["archives"][src_zip.name]["sha256"] != src_sha or ext_manifest["archives"][rep_zip.name]["sha256"] != rep_sha:
        raise RuntimeError("External package_manifest.json does not match actual dist ZIP hashes!")

    orig_stats_p = work_root / "analysis" / "r4_statistics.json"
    orig_stats = json.loads(orig_stats_p.read_text(encoding="utf-8")) if orig_stats_p.exists() else None

    checks = {
        "external_sha256_and_manifest_exact": True,
        "source_zip_crc_and_internal_manifest": False,
        "repro_zip_crc_and_internal_manifest": False,
        "cache_free_reproduction_exact": False,
        "cleanroom_t10_dual_path": False,
        "cleanroom_mini_pilot_runs": False,
        "leak_scanner_canary_detected": False,
        "zero_personal_path_leaks_all_files": False,
        "neg_tamper_raw_row_detected": False,
        "neg_missing_run_id_detected": False,
        "neg_deadline_tamper_detected": False,
        "neg_code_tamper_rejected": False,
        "neg_missing_dep_rejected": False,
        "neg_corrupt_zip_crc_detected": False,
    }
    negative_details = {}
    leaks_found = []

    with tempfile.TemporaryDirectory(prefix="r4_clean_src_") as td_s, tempfile.TemporaryDirectory(prefix="r4_clean_rep_") as td_r:
        tmp_s = pathlib.Path(td_s)
        tmp_r = pathlib.Path(td_r)

        src_v = _verify_zip_against_internal_manifest(src_zip, tmp_s, release_id)
        checks["source_zip_crc_and_internal_manifest"] = (
            src_v["entries"] == ext_manifest["archives"][src_zip.name]["total_zip_entries"]
        )
        rep_v = _verify_zip_against_internal_manifest(rep_zip, tmp_r, release_id)
        checks["repro_zip_crc_and_internal_manifest"] = (
            rep_v["entries"] == ext_manifest["archives"][rep_zip.name]["total_zip_entries"]
        )

        # 2. Personal path / secret leak scan across ALL extracted files (including audit_r4.py itself!)
        leaks_found = scan_tree_for_personal_leaks(tmp_r) + scan_tree_for_personal_leaks(tmp_s)
        checks["zero_personal_path_leaks_all_files"] = (len(leaks_found) == 0)

        # Positive canary test: verify scanner actually catches a planted personal path!
        with tempfile.TemporaryDirectory(prefix="r4_canary_") as td_c:
            cp = pathlib.Path(td_c) / "canary_sample.txt"
            fake_path = "C:" + "\\" + "Us" + "ers" + "\\" + "TestPerson" + "\\" + "secret.txt"
            cp.write_text(f"path = {fake_path}\n", encoding="utf-8")
            canary_hits = scan_tree_for_personal_leaks(pathlib.Path(td_c))
            checks["leak_scanner_canary_detected"] = (len(canary_hits) == 1 and canary_hits[0]["file"] == "canary_sample.txt")

        # 3. Cache-free reproduction from raw interval logs inside clean room
        for stale in (
            tmp_r / "analysis" / "r4_statistics.json",
            tmp_r / "analysis" / "r4_statistics_DRAFT.json",
            tmp_r / "audit" / "t10_dual_path_report.json",
        ):
            if stale.exists():
                stale.unlink()

        r_an = subprocess.run(
            [sys.executable, str(tmp_r / "analysis" / "analyze_r4.py"), "--work-root", str(tmp_r), "--boot-resamples", str(boot_resamples)],
            capture_output=True, text=True,
        )
        if r_an.returncode != 0:
            raise RuntimeError(f"Clean-room analyze_r4 failed: {r_an.stderr}")

        r_t10 = subprocess.run(
            [sys.executable, str(tmp_r / "analysis" / "verify_dual_path_T10.py"), "--work-root", str(tmp_r)],
            capture_output=True, text=True,
        )
        if r_t10.returncode != 0:
            raise RuntimeError(f"Clean-room T10 failed: {r_t10.stderr}")
        checks["cleanroom_t10_dual_path"] = True

        repro_stats = json.loads((tmp_r / "analysis" / "r4_statistics.json").read_text(encoding="utf-8"))
        if orig_stats is not None:
            for fk, fval in orig_stats["families"].items():
                if fk not in repro_stats["families"]:
                    raise RuntimeError(f"Clean-room missing family {fk}")
                for ck, cv in fval["contrasts"].items():
                    rv = repro_stats["families"][fk]["contrasts"][ck]
                    if abs(cv["mean_diff"] - rv["mean_diff"]) >= 1e-12 or abs(cv["holm_p"] - rv["holm_p"]) >= 1e-12:
                        raise RuntimeError(f"Clean-room mismatch on {fk} / {ck}")
        checks["cache_free_reproduction_exact"] = True

        # 4. Run a tiny real pilot inside clean room using ONLY extracted code_v1_4_0!
        clean_env = {**os.environ, "PYTHONPATH": str(tmp_r / "code_v1_4_0")}
        r_pil = subprocess.run(
            [sys.executable, "-c",
             "from src.envs.factory import make_env; "
             "from src.schedulers.rb_dlgpr import RBDLGPRConfig, RBDLGPRRunner; "
             "cfg = RBDLGPRConfig(env_id='Tactical-Grid-Treasure-v2', seed=8202, n_intervals=2, budget_rollouts=18, k_test=2, test_split='pilot'); "
             "out = RBDLGPRRunner(cfg, lambda: make_env('Tactical-Grid-Treasure-v2')).run(); "
             "assert out['invariant_ok'] is True and len(out['interval_records']) == 2; print('CLEAN_PILOT_OK')"],
            capture_output=True, text=True, env=clean_env,
        )
        checks["cleanroom_mini_pilot_runs"] = (r_pil.returncode == 0 and "CLEAN_PILOT_OK" in r_pil.stdout)

        # 5. Negative Test Suite (T19: verify BOTH non-zero exit code AND expected error message!)
        gz_files = sorted((tmp_r / "data").glob("*_intervals.jsonl.gz"))
        if not gz_files:
            raise RuntimeError("No raw *_intervals.jsonl.gz in reproducibility archive!")

        # Neg A: Tamper raw interval return -> MUST fail with reconciliation mismatch!
        t_gz = gz_files[0]
        orig_gz_bytes = t_gz.read_bytes()
        rows = [json.loads(ln) for ln in gzip.open(t_gz, "rt", encoding="utf-8") if ln.strip()]
        rows[0]["incumbent_eval_return"] = float(rows[0]["incumbent_eval_return"]) + 12345.0
        with gzip.open(t_gz, "wt", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        r_na = subprocess.run(
            [sys.executable, str(tmp_r / "analysis" / "analyze_r4.py"), "--work-root", str(tmp_r), "--boot-resamples", "200"],
            capture_output=True, text=True,
        )
        t_gz.write_bytes(orig_gz_bytes)  # restore
        checks["neg_tamper_raw_row_detected"] = (r_na.returncode != 0 and "reconciliation mismatch" in r_na.stderr)
        negative_details["neg_tamper_raw_row"] = {"rc": r_na.returncode, "stderr_head": r_na.stderr.strip()[:200]}

        # Neg B: Delete 1 run_id from summary -> MUST fail with run_id set mismatch!
        bname = t_gz.name.replace("_intervals.jsonl.gz", "")
        t_sum = tmp_r / "data" / f"{bname}_summary.jsonl"
        orig_sum_bytes = t_sum.read_bytes()
        s_lines = [ln for ln in orig_sum_bytes.decode("utf-8").splitlines() if ln.strip()]
        t_sum.write_text("\n".join(s_lines[1:]) + "\n", encoding="utf-8")
        r_nb = subprocess.run(
            [sys.executable, str(tmp_r / "analysis" / "analyze_r4.py"), "--work-root", str(tmp_r), "--boot-resamples", "200"],
            capture_output=True, text=True,
        )
        t_sum.write_bytes(orig_sum_bytes)  # restore
        checks["neg_missing_run_id_detected"] = (r_nb.returncode != 0 and "run_id set mismatch" in r_nb.stderr)
        negative_details["neg_missing_run_id"] = {"rc": r_nb.returncode, "stderr_head": r_nb.stderr.strip()[:200]}

        # Neg C: Tamper wall-clock publish_ns > deadline_ns -> MUST fail with deadline violation!
        wc_gzs = [p for p in gz_files if p.name.startswith("E5") or p.name.startswith("E7")]
        if wc_gzs:
            w_gz = wc_gzs[0]
            orig_w = w_gz.read_bytes()
            w_rows = [json.loads(ln) for ln in gzip.open(w_gz, "rt", encoding="utf-8") if ln.strip()]
            w_rows[0]["publish_ns"] = int(w_rows[0]["deadline_ns"]) + 5000
            with gzip.open(w_gz, "wt", encoding="utf-8") as f:
                for row in w_rows:
                    f.write(json.dumps(row) + "\n")
            r_nc = subprocess.run(
                [sys.executable, str(tmp_r / "analysis" / "analyze_r4.py"), "--work-root", str(tmp_r), "--boot-resamples", "200"],
                capture_output=True, text=True,
            )
            w_gz.write_bytes(orig_w)
            checks["neg_deadline_tamper_detected"] = (r_nc.returncode != 0 and "deadline violation" in r_nc.stderr.lower())
            negative_details["neg_deadline_tamper"] = {"rc": r_nc.returncode, "stderr_head": r_nc.stderr.strip()[:200]}
        else:
            checks["neg_deadline_tamper_detected"] = False
            negative_details["neg_deadline_tamper"] = {"note": "No Account B block found in archive"}

        # Neg D: Tamper code file after lock -> pipeline run MUST reject with expected message!
        py_target = tmp_r / "code_v1_4_0" / "src" / "__init__.py"
        orig_py = py_target.read_text(encoding="utf-8")
        py_target.write_text(orig_py + "\n# tamper\n", encoding="utf-8")
        r_nd = subprocess.run(
            [sys.executable, "-m", "pipeline", "--work-root", str(tmp_r), "--code-root", str(tmp_r / "code_v1_4_0"), "run", "--block", "E6"],
            capture_output=True, text=True, env=clean_env,
        )
        py_target.write_text(orig_py, encoding="utf-8")
        checks["neg_code_tamper_rejected"] = (r_nd.returncode != 0 and "Code tree modified after lock" in r_nd.stderr)
        negative_details["neg_code_tamper"] = {"rc": r_nd.returncode, "stderr_head": r_nd.stderr.strip()[:200]}

        # Neg E: Missing native dependency -> MUST fail cleanly with expected error!
        r_ne = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.modules['minigrid'] = None; "
             "from src.envs.factory import make_env; make_env('MiniGrid-DoorKey-5x5-v0')"],
            capture_output=True, text=True, env=clean_env,
        )
        checks["neg_missing_dep_rejected"] = (r_ne.returncode != 0 and "Native MiniGrid/Gymnasium required" in r_ne.stderr)
        negative_details["neg_missing_dep"] = {"rc": r_ne.returncode, "stderr_head": r_ne.stderr.strip()[:200]}

        # Neg F: Corrupt ZIP compressed payload byte -> CRC testzip MUST detect corruption!
        with tempfile.TemporaryDirectory(prefix="r4_badzip_") as td_bz:
            bz = pathlib.Path(td_bz) / "corrupt.zip"
            raw_b = bytearray(rep_zip.read_bytes())
            with zipfile.ZipFile(rep_zip, "r") as zref:
                first_nonempty = next(zi for zi in zref.infolist() if zi.compress_size > 4)
                # Local file header is 30 bytes + filename + extra; flip byte inside compressed payload
                target_off = first_nonempty.header_offset + 30 + len(first_nonempty.filename.encode("utf-8")) + len(first_nonempty.extra) + 2
            raw_b[target_off] ^= 0xFF
            bz.write_bytes(bytes(raw_b))
            crc_failed = False
            try:
                with zipfile.ZipFile(bz, "r") as zf:
                    if zf.testzip() is not None:
                        crc_failed = True
            except Exception:
                crc_failed = True
            checks["neg_corrupt_zip_crc_detected"] = crc_failed

    all_ok = all(checks.values())
    report = {
        "t11_clean_room_passed": all_ok,
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "release_id": release_id,
        "tested_archives": {
            src_zip.name: {"sha256": src_sha, "entries": ext_manifest["archives"][src_zip.name]["total_zip_entries"]},
            rep_zip.name: {"sha256": rep_sha, "entries": ext_manifest["archives"][rep_zip.name]["total_zip_entries"]},
        },
        "checks": checks,
        "personal_path_leaks": leaks_found,
        "negative_test_details": negative_details,
    }
    out_p = dist_dir / "t11_cleanroom_audit.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[T11 R4] Clean-room audit passed={all_ok} (release_id={release_id}): {out_p}", flush=True)
    if not all_ok:
        failed_k = [k for k, v in checks.items() if not v]
        print(f"[T11 R4 FAILED CHECKS] {failed_k}", file=sys.stderr)
        raise SystemExit(2)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=pathlib.Path, required=True)
    p.add_argument("--boot-resamples", type=int, default=50000)
    args = p.parse_args()
    run_t11_audit(args.work_root.resolve(), boot_resamples=args.boot_resamples)


if __name__ == "__main__":
    main()

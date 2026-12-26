"""Strict cache provenance verification & atomic persistence with fsync + readback verification (v1.4.0, T07/T14)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
from typing import Any, Dict, Optional, Tuple


CACHE_SCHEMA_VERSION = "R4_cache_v1.4.0"
DATA_SCHEMA_VERSION = "R4_data_v1.4.0"


def canonical_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _check_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]")
        return


def build_cache_fingerprint(
    run_id: str,
    code_sha256: str,
    config_obj: Dict[str, Any],
    env_lock_sha256: str,
    machine_profile: str,
    seed_manifest_sha256: str,
    protocol_version: str,
    expected_intervals: int,
    seed: int = 0,
    plan_sha256: str = "",
    data_schema_version: str = DATA_SCHEMA_VERSION,
) -> Dict[str, Any]:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "data_schema_version": str(data_schema_version),
        "run_id": str(run_id),
        "protocol_version": str(protocol_version),
        "code_sha256": str(code_sha256),
        "config_hash": canonical_hash(config_obj),
        "env_lock_sha256": str(env_lock_sha256),
        "machine_profile": str(machine_profile),
        "seed_manifest_sha256": str(seed_manifest_sha256),
        "plan_sha256": str(plan_sha256),
        "seed": int(seed),
        "expected_intervals": int(expected_intervals),
    }


def validate_run_payload(
    summary: Dict[str, Any],
    interval_records: list,
    expected_run_id: str,
    expected_intervals: int,
    is_wallclock: bool = False,
) -> None:
    """Non-assert runtime validation enforced even under `python -O` (T13/T14)."""
    if not isinstance(summary, dict) or not isinstance(interval_records, list):
        raise RuntimeError("Invalid payload types for summary/interval_records.")
    if summary.get("run_id") != expected_run_id:
        raise RuntimeError(f"Summary run_id mismatch: {summary.get('run_id')!r} != {expected_run_id!r}")
    if summary.get("invariant_ok") is not True:
        raise RuntimeError(f"Run {expected_run_id} failed invariant_ok check.")
    if len(interval_records) != int(expected_intervals):
        raise RuntimeError(
            f"Interval count mismatch for {expected_run_id}: got {len(interval_records)} != expected {expected_intervals}"
        )
    seen_taus = []
    for idx, rec in enumerate(interval_records):
        if rec.get("run_id") != expected_run_id:
            raise RuntimeError(
                f"Interval[{idx}] run_id mismatch: {rec.get('run_id')!r} != {expected_run_id!r}"
            )
        tau = rec.get("interval_idx")
        if isinstance(tau, bool) or not isinstance(tau, int):
            raise RuntimeError(f"Non-integer interval_idx in {expected_run_id}: {tau!r}")
        seen_taus.append(tau)
        if is_wallclock:
            if int(rec["publish_ns"]) > int(rec["deadline_ns"]):
                raise RuntimeError(
                    f"Wall-clock deadline violation in {expected_run_id} tau={tau}: "
                    f"publish_ns={rec['publish_ns']} > deadline_ns={rec['deadline_ns']}"
                )
            if "publish_post_ns" in rec and int(rec["publish_post_ns"]) > int(rec["deadline_ns"]) and rec.get("publish_status") == "published_ontime":
                raise RuntimeError(
                    f"Critical-region deadline violation in {expected_run_id} tau={tau}: "
                    f"publish_post_ns={rec['publish_post_ns']} > deadline_ns={rec['deadline_ns']}"
                )
    if seen_taus != list(range(1, int(expected_intervals) + 1)):
        raise RuntimeError(f"Invalid interval sequence for {expected_run_id}: {seen_taus[:5]}..{seen_taus[-5:]}")
    _check_all_finite(summary, f"{expected_run_id}.summary")
    _check_all_finite(interval_records, f"{expected_run_id}.intervals")


def save_cache_atomic(
    path: pathlib.Path,
    summary: Dict[str, Any],
    interval_records: list,
    fingerprint: Dict[str, Any],
    is_wallclock: bool = False,
) -> None:
    validate_run_payload(
        summary=summary,
        interval_records=interval_records,
        expected_run_id=str(fingerprint["run_id"]),
        expected_intervals=int(fingerprint["expected_intervals"]),
        is_wallclock=is_wallclock,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload_core = {
        "fingerprint": fingerprint,
        "summary": summary,
        "interval_records": interval_records,
    }
    expected_sha = canonical_hash(payload_core)
    envelope = {
        **payload_core,
        "artifact_sha256": expected_sha,
    }
    serialized = json.dumps(envelope, sort_keys=True) + "\n"
    tmp = path.with_suffix(path.suffix + f".pid{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(serialized)
        f.flush()
        os.fsync(f.fileno())
    # Read-back verification BEFORE atomic rename!
    rb = json.loads(tmp.read_text(encoding="utf-8"))
    rb_core = {"fingerprint": rb["fingerprint"], "summary": rb["summary"], "interval_records": rb["interval_records"]}
    if rb.get("artifact_sha256") != expected_sha or canonical_hash(rb_core) != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Atomic cache readback verification failed for {path}")
    os.replace(tmp, path)


def validate_and_load_cache(
    path: pathlib.Path,
    expected_fingerprint: Dict[str, Any],
    quarantine_dir: Optional[pathlib.Path] = None,
    is_wallclock: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Strictly verify cached run artifact against expected fingerprint, schema, run_id, interval sequence, finiteness, and hash."""
    if not path.exists():
        return None, "missing"

    try:
        raw_text = path.read_text(encoding="utf-8")
        obj = json.loads(raw_text)
    except Exception as exc:
        _quarantine_dirty(path, quarantine_dir, "corrupt_json")
        return None, f"corrupt_json:{exc}"

    if not isinstance(obj, dict):
        _quarantine_dirty(path, quarantine_dir, "invalid_root")
        return None, "invalid_root"

    for key in ("fingerprint", "summary", "interval_records", "artifact_sha256"):
        if key not in obj:
            _quarantine_dirty(path, quarantine_dir, f"missing_key_{key}")
            return None, f"missing_key:{key}"

    payload_core = {
        "fingerprint": obj["fingerprint"],
        "summary": obj["summary"],
        "interval_records": obj["interval_records"],
    }
    if canonical_hash(payload_core) != obj["artifact_sha256"]:
        _quarantine_dirty(path, quarantine_dir, "hash_mismatch")
        return None, "hash_mismatch"

    fp = obj["fingerprint"]
    for k, exp_v in expected_fingerprint.items():
        if fp.get(k) != exp_v:
            return None, f"fingerprint_mismatch:{k}"

    summary = obj["summary"]
    intervals = obj["interval_records"]
    if not isinstance(summary, dict) or not isinstance(intervals, list):
        _quarantine_dirty(path, quarantine_dir, "bad_types")
        return None, "bad_types"

    if summary.get("run_id") != expected_fingerprint["run_id"]:
        return None, "run_id_mismatch"
    if summary.get("invariant_ok") is not True:
        return None, "invariant_not_ok"
    if len(intervals) != int(expected_fingerprint["expected_intervals"]):
        return None, f"interval_count_mismatch:{len(intervals)}!={expected_fingerprint['expected_intervals']}"

    seen_taus = []
    for r in intervals:
        if r.get("run_id") != expected_fingerprint["run_id"]:
            return None, "interval_run_id_mismatch"
        tau = r.get("interval_idx", -1)
        if isinstance(tau, bool) or not isinstance(tau, int):
            return None, "interval_idx_bad_type"
        seen_taus.append(tau)
        if is_wallclock and int(r.get("publish_ns", 1)) > int(r.get("deadline_ns", 0)):
            return None, "wallclock_deadline_violation"
    if seen_taus != list(range(1, int(expected_fingerprint["expected_intervals"]) + 1)):
        return None, "interval_sequence_invalid"

    try:
        _check_all_finite(summary, "summary")
        _check_all_finite(intervals, "intervals")
    except ValueError:
        _quarantine_dirty(path, quarantine_dir, "non_finite")
        return None, "non_finite"

    return obj, "ok"


def _quarantine_dirty(path: pathlib.Path, quarantine_dir: Optional[pathlib.Path], reason: str) -> None:
    if quarantine_dir is None:
        return
    try:
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        dest = quarantine_dir / f"{path.stem}__{reason}{path.suffix}"
        if path.exists():
            os.replace(path, dest)
    except Exception:
        pass

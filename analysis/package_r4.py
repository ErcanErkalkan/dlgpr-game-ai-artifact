"""Non-circular, release-ID-bound R4 source and reproducibility packager (v1.4.0, T17).

Eliminates R3's circular archive mismatch (108 ZIP entries vs stale 104-entry internal manifest):
1. Stages all payload files cleanly in temporary staging trees (strictly excluding ZIPs,
   external dist manifests, post-packaging T11 reports, caches, and drafts).
2. Computes exact payload SHA-256 manifest (`payload_manifest.json`) inside each staging tree
   WITHOUT self-referencing the manifest or the final ZIP hash.
3. Builds both ZIPs once immutably and verifies CRC + exact entry counts.
4. Writes external `dist/package_manifest.json` and `dist/SHA256SUMS.txt` beside the ZIPs
   WITHOUT ever modifying the ZIP files afterwards.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import shutil
import tempfile
import zipfile
from typing import Dict, List, Set


FORBIDDEN_INTERNAL_NAMES = {
    "package_manifest.json",
    "t11_cleanroom_audit.json",
    "SHA256SUMS.txt",
}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _copy_tree_filtered(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    exclude_dirs: Set[str] | None = None,
    exclude_exts: Set[str] | None = None,
    exclude_names: Set[str] | None = None,
) -> List[pathlib.Path]:
    exclude_dirs = set(exclude_dirs or set())
    exclude_exts = {e.lower() for e in (exclude_exts or set())}
    exclude_names = set(exclude_names or set()) | FORBIDDEN_INTERNAL_NAMES
    copied: List[pathlib.Path] = []
    if not src_dir.exists():
        return copied
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in exclude_dirs for part in p.parts):
            continue
        if p.suffix.lower() in exclude_exts or p.suffix.lower() == ".zip":
            continue
        if p.name in exclude_names:
            continue
        rel = p.relative_to(src_dir)
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        copied.append(target)
    return copied


def _build_staged_zip(stage_root: pathlib.Path, zip_path: pathlib.Path, release_id: str, package_kind: str) -> Dict[str, object]:
    payload_files = sorted(p for p in stage_root.rglob("*") if p.is_file())
    entries_manifest = []
    for p in payload_files:
        rel = str(p.relative_to(stage_root)).replace("\\", "/")
        if rel.endswith(".zip") or p.name in FORBIDDEN_INTERNAL_NAMES:
            raise RuntimeError(f"Forbidden circular file staged in {package_kind}: {rel}")
        entries_manifest.append({
            "path": rel,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        })

    # Write non-circular payload manifest (excludes itself and the outer ZIP hash!)
    pm_obj = {
        "release_id": release_id,
        "protocol_version": "R4_v1.4.0",
        "package_kind": package_kind,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "payload_file_count": len(entries_manifest),
        "files": entries_manifest,
    }
    pm_path = stage_root / "payload_manifest.json"
    pm_path.write_text(json.dumps(pm_obj, indent=2) + "\n", encoding="utf-8")

    # Zip immutably in deterministic sorted order
    all_to_zip = sorted(p for p in stage_root.rglob("*") if p.is_file())
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_to_zip:
            arc = str(p.relative_to(stage_root)).replace("\\", "/")
            zf.write(p, arc)

    # Verify CRC and exact entry count BEFORE replacing final ZIP
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        bad = zf.testzip()
        names = zf.namelist()
    if bad is not None:
        tmp_zip.unlink(missing_ok=True)
        raise RuntimeError(f"CRC check failed while building {zip_path.name}: {bad}")
    if len(names) != len(entries_manifest) + 1:
        tmp_zip.unlink(missing_ok=True)
        raise RuntimeError(f"Entry count mismatch in {zip_path.name}: {len(names)} != {len(entries_manifest) + 1}")

    shutil.move(str(tmp_zip), str(zip_path))
    return {
        "filename": zip_path.name,
        "release_id": release_id,
        "bytes": int(zip_path.stat().st_size),
        "total_zip_entries": len(names),
        "payload_file_count": len(entries_manifest),
        "includes_payload_manifest": True,
        "crc_bad_file": None,
        "sha256": sha256_file(zip_path),
    }


def package_all(work_root: pathlib.Path, release_id: str | None = None) -> Dict[str, object]:
    dist_dir = work_root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    rel_id = release_id or f"R4_v1.4.0_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    src_zip = dist_dir / "R4_source_package.zip"
    rep_zip = dist_dir / "R4_reproducibility_package.zip"

    with tempfile.TemporaryDirectory(prefix="r4_stage_src_") as td_src, tempfile.TemporaryDirectory(prefix="r4_stage_rep_") as td_rep:
        st_src = pathlib.Path(td_src)
        st_rep = pathlib.Path(td_rep)

        # 1. Source package staging
        tex_junk = {".aux", ".log", ".out", ".bbl", ".blg", ".fls", ".fdb_latexmk", ".synctex.gz", ".spl"}
        _copy_tree_filtered(work_root / "manuscript", st_src / "manuscript", exclude_exts=tex_junk)
        _copy_tree_filtered(work_root / "supplement", st_src / "supplement", exclude_exts=tex_junk)
        _copy_tree_filtered(work_root / "submission", st_src / "submission")
        for extra_name in ("README.md", "README_REPRODUCIBILITY.md"):
            ep = work_root / extra_name
            if ep.exists():
                shutil.copy2(ep, st_src / extra_name)

        # 2. Reproducibility package staging
        _copy_tree_filtered(work_root / "code_v1_4_0", st_rep / "code_v1_4_0", exclude_dirs={"__pycache__", ".pytest_cache"})
        _copy_tree_filtered(work_root / "protocol", st_rep / "protocol")
        _copy_tree_filtered(work_root / "tests", st_rep / "tests", exclude_dirs={"__pycache__", ".pytest_cache"})
        _copy_tree_filtered(work_root / "analysis", st_rep / "analysis", exclude_dirs={"__pycache__"})
        _copy_tree_filtered(
            work_root / "audit", st_rep / "audit",
            exclude_names=FORBIDDEN_INTERNAL_NAMES,
        )
        for extra_name in ("README.md", "README_REPRODUCIBILITY.md"):
            ep = work_root / extra_name
            if ep.exists():
                shutil.copy2(ep, st_rep / extra_name)
        # Canonical summary JSONLs and compressed raw interval traces ONLY (no per-run caches or drafts!)
        data_dir = work_root / "data"
        if data_dir.exists():
            (st_rep / "data").mkdir(parents=True, exist_ok=True)
            for p in sorted(data_dir.iterdir()):
                if p.is_file() and (p.name.endswith("_summary.jsonl") or p.name.endswith("_intervals.jsonl.gz")):
                    shutil.copy2(p, st_rep / "data" / p.name)

        src_info = _build_staged_zip(st_src, src_zip, rel_id, "source_package")
        rep_info = _build_staged_zip(st_rep, rep_zip, rel_id, "reproducibility_package")

    # Write EXTERNAL manifests strictly OUTSIDE the ZIPs (never modify ZIPs after hashing!)
    sha_lines = [
        f"{src_info['sha256']}  {src_info['filename']}",
        f"{rep_info['sha256']}  {rep_info['filename']}",
    ]
    (dist_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "release_id": rel_id,
        "protocol_version": "R4_v1.4.0",
        "packaged_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "archives": {
            src_info["filename"]: src_info,
            rep_info["filename"]: rep_info,
        },
    }
    (dist_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[PACKAGE R4] Built and CRC-verified release_id={rel_id}: {list(manifest['archives'].keys())}", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=pathlib.Path, required=True)
    p.add_argument("--release-id", type=str, default=None)
    args = p.parse_args()
    package_all(args.work_root.resolve(), release_id=args.release_id)


if __name__ == "__main__":
    main()

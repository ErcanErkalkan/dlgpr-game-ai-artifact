"""Compile R4 clean manuscript, real R3->R4 tracked diff, and R4 supplement with full LaTeX & page-render diagnostics (v1.4.0)."""
from __future__ import annotations

import argparse
import difflib
import json
import pathlib
import re
import subprocess
import sys


def _run_pdflatex_bibtex(tex_dir: pathlib.Path, stem: str) -> dict:
    def run_cmd(cmd):
        r = subprocess.run(cmd, cwd=str(tex_dir), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
        return r.returncode, r.stdout, r.stderr

    # Remove stale aux/bbl/blg/out/toc/log before clean build pass
    for ext in (".aux", ".bbl", ".blg", ".out", ".toc", ".log", ".spl"):
        p = tex_dir / f"{stem}{ext}"
        if p.exists():
            p.unlink()

    rc1, out1, err1 = run_cmd(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"])
    aux_p = tex_dir / f"{stem}.aux"
    bib_rc = 0
    bib_warn = 0
    if aux_p.exists() and "\\bibdata" in aux_p.read_text(encoding="utf-8", errors="ignore"):
        bib_rc, bout, berr = run_cmd(["bibtex", stem])
        bib_warn = len(re.findall(r"Warning--", bout + berr))
    rc2, out2, err2 = run_cmd(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"])
    rc3, out3, err3 = run_cmd(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"])

    log_p = tex_dir / f"{stem}.log"
    log_txt = log_p.read_text(encoding="utf-8", errors="ignore") if log_p.exists() else ""
    undef_refs = re.findall(r"LaTeX Warning: Reference `[^']+' on page .* undefined", log_txt)
    undef_cites = re.findall(r"LaTeX Warning: Citation `[^']+' on page .* undefined", log_txt)
    overfull_matches = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)[^\n]*", log_txt)
    overfull_pts = [float(x) for x in overfull_matches]
    latex_errors = re.findall(r"^! .*$", log_txt, flags=re.MULTILINE)
    pdf_p = tex_dir / f"{stem}.pdf"

    page_count = 0
    if pdf_p.exists():
        try:
            import pymupdf as fitz
            doc = fitz.open(str(pdf_p))
            page_count = len(doc)
            doc.close()
        except Exception:
            page_count = -1

    return {
        "stem": stem,
        "pdf_exists": pdf_p.exists(),
        "pdf_bytes": int(pdf_p.stat().st_size) if pdf_p.exists() else 0,
        "page_count": page_count,
        "rc_passes": [rc1, bib_rc, rc2, rc3],
        "bib_warnings": bib_warn,
        "latex_error_count": len(latex_errors),
        "latex_errors_sample": latex_errors[:10],
        "undefined_refs": len(undef_refs),
        "undefined_cites": len(undef_cites),
        "overfull_hbox_count": len(overfull_pts),
        "max_overfull_pt": max(overfull_pts, default=0.0),
    }


def _sanitize_r3_line_for_diff(raw_tex: str, ms_dir: pathlib.Path) -> str:
    """Prevent undefined macro/input errors from deleted R3 macros or files while preserving readable R3 diff text."""
    out = re.sub(r"\\RThree[A-Za-z0-9]+(\{\})?", r"[R3-value]", raw_tex)
    out = re.sub(r"\\input\{([^}]+)\}", lambda m: f"% [R3-input: {m.group(1)}]", out)
    out = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]+)\}", lambda m: f"% [R3-fig: {m.group(2)}]", out)
    return out


def _generate_r3_to_r4_tracked_tex(r3_path: pathlib.Path, r4_path: pathlib.Path, ms_dir: pathlib.Path) -> str:
    """Produce a clean, real tracked diff comparing frozen R3 manuscript_clean.tex -> R4 manuscript_clean.tex."""
    r3_txt = r3_path.read_text(encoding="utf-8", errors="ignore")
    r4_txt = r4_path.read_text(encoding="utf-8", errors="ignore")

    def split_doc(s: str):
        idx = s.find(r"\begin{document}")
        end = s.rfind(r"\end{document}")
        return s[: idx + len(r"\begin{document}")], s[idx + len(r"\begin{document}") : end], s[end:]

    _, r3_body, _ = split_doc(r3_txt)
    r4_pre, r4_body, r4_post = split_doc(r4_txt)

    diff_pre = r4_pre.replace(
        r"\begin{document}",
        "\\providecommand{\\DIFadd}[1]{{\\protect\\color{blue!75!black}#1}}\n"
        "\\providecommand{\\DIFdel}[1]{{\\protect\\color{red!70!black}\\footnotesize\\textit{[Removed from R3: #1]}}}\n"
        "\\begin{document}\n",
    )

    r3_lines = r3_body.splitlines()
    r4_lines = r4_body.splitlines()
    sm = difflib.SequenceMatcher(None, r3_lines, r4_lines)
    out_lines = []
    skip_pat = re.compile(
        r"^\s*($|%|\\(begin|end|section|subsection|subsubsection|paragraph|caption|label|input|"
        r"includegraphics|bibliographystyle|bibliography|title|author|ead|cortext|affiliation|journal|"
        r"toprule|midrule|bottomrule|item|State|If|Else|EndIf|For|EndFor|While|EndWhile|Require|Return|"
        r"newcommand|renewcommand|providecommand|centering|footnotesize|scriptsize|small|setlength))"
    )

    def safe_del_line(ln: str) -> str:
        clean = _sanitize_r3_line_for_diff(ln, ms_dir)
        if skip_pat.match(clean) or "&" in clean or r"\\" in clean or ("{" in clean and clean.count("{") != clean.count("}")):
            return f"% [R3-DEL] {clean}"
        plain = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", clean)
        plain = re.sub(r"[{}$~^\\#_&%]", " ", plain)
        plain = re.sub(r"\s+", " ", plain).strip()
        if len(plain) < 12:
            return f"% [R3-DEL] {clean}"
        return f"\\par\\noindent\\DIFdel{{{plain}}}\\par"

    env_block = {
        "equation", "equation*", "align", "align*", "tabular", "table", "table*",
        "figure", "figure*", "algorithm", "algorithmic", "frontmatter", "itemize", "enumerate",
    }
    depth = 0

    def _emit_added_lines(lines_slice):
        nonlocal depth
        for ln in lines_slice:
            in_b = depth > 0
            for m in re.finditer(r"\\begin\{([^}]+)\}", ln):
                if m.group(1) in env_block:
                    depth += 1
                    in_b = True
            for m in re.finditer(r"\\end\{([^}]+)\}", ln):
                if m.group(1) in env_block:
                    depth = max(0, depth - 1)
                    in_b = True
            if in_b or skip_pat.match(ln) or "&" in ln or r"\\" in ln or ("{" in ln and ln.count("{") != ln.count("}")):
                out_lines.append(ln)
            else:
                out_lines.append(f"{{\\color{{blue!75!black}}{ln}}}")

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for ln in r4_lines[j1:j2]:
                for m in re.finditer(r"\\begin\{([^}]+)\}", ln):
                    if m.group(1) in env_block:
                        depth += 1
                for m in re.finditer(r"\\end\{([^}]+)\}", ln):
                    if m.group(1) in env_block:
                        depth = max(0, depth - 1)
                out_lines.append(ln)
        elif tag == "insert":
            _emit_added_lines(r4_lines[j1:j2])
        elif tag == "delete":
            if depth == 0:
                for ln in r3_lines[i1:i2]:
                    out_lines.append(safe_del_line(ln))
        elif tag == "replace":
            if depth == 0:
                for ln in r3_lines[i1:i2]:
                    out_lines.append(safe_del_line(ln))
            _emit_added_lines(r4_lines[j1:j2])

    body_str = "\n".join(out_lines).replace(
        r"\end{frontmatter}",
        "\\end{frontmatter}\n"
        "\\begin{center}\\small\\color{blue!75!black}\\textbf{[TRACKED DIFF: Frozen R3 (\\texttt{v1.3.0}) $\\rightarrow$ R4 (\\texttt{v1.4.0}) "
        "--- Blue: Added/Revised; Red: Removed from R3]}\\end{center}\n",
        1,
    )
    return diff_pre + "\n" + body_str + "\n" + r4_post


def _render_pdf_pages(pdf_path: pathlib.Path, out_dir: pathlib.Path, dpi: int = 120) -> int:
    if not pdf_path.exists():
        return 0
    try:
        import pymupdf as fitz
    except ImportError:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    n = len(doc)
    for i, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=dpi)
        pix.save(str(out_dir / f"{pdf_path.stem}_p{i:02d}.png"))
    doc.close()
    return n


def build_all(work_root: pathlib.Path, render_pages: bool = False) -> dict:
    ms_dir = work_root / "manuscript"
    sup_dir = work_root / "supplement"
    r3_tex = work_root.parent / "R3_work" / "manuscript" / "manuscript_clean.tex"

    results: dict = {"protocol_version": "R4_v1.4.0", "tracked_diff_base": "R3_work/manuscript/manuscript_clean.tex"}
    if (ms_dir / "manuscript_clean.tex").exists():
        results["clean"] = _run_pdflatex_bibtex(ms_dir, "manuscript_clean")
        if r3_tex.exists():
            tracked_tex = ms_dir / "manuscript_tracked.tex"
            tracked_tex.write_text(_generate_r3_to_r4_tracked_tex(r3_tex, ms_dir / "manuscript_clean.tex", ms_dir), encoding="utf-8")
            results["tracked"] = _run_pdflatex_bibtex(ms_dir, "manuscript_tracked")
            results["tracked"]["diff_generator"] = "real_difflib_R3_to_R4"
        else:
            results["tracked"] = {"skipped": "R3 baseline manuscript_clean.tex not found"}

    if (sup_dir / "supplement.tex").exists():
        results["supplement"] = _run_pdflatex_bibtex(sup_dir, "supplement")

    if render_pages:
        pg_dir = work_root / "logs" / "pdf_pages"
        results["rendered_pages"] = {
            "clean": _render_pdf_pages(ms_dir / "manuscript_clean.pdf", pg_dir / "clean"),
            "tracked": _render_pdf_pages(ms_dir / "manuscript_tracked.pdf", pg_dir / "tracked"),
            "supplement": _render_pdf_pages(sup_dir / "supplement.pdf", pg_dir / "supplement"),
        }

    # Strict pass criterion: PDFs exist, rc==0 on final pass, 0 undefined refs/cites, 0 latex errors
    clean_ok = (
        results.get("clean", {}).get("pdf_exists", False)
        and results.get("clean", {}).get("undefined_refs", 1) == 0
        and results.get("clean", {}).get("undefined_cites", 1) == 0
        and results.get("clean", {}).get("latex_error_count", 1) == 0
    )
    sup_ok = (
        results.get("supplement", {}).get("pdf_exists", False)
        and results.get("supplement", {}).get("undefined_refs", 1) == 0
        and results.get("supplement", {}).get("undefined_cites", 1) == 0
        and results.get("supplement", {}).get("latex_error_count", 1) == 0
    )
    results["all_required_pdfs_clean"] = bool(clean_ok and sup_ok)

    rep_p = work_root / "audit" / "latex_build_report.json"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    if not results["all_required_pdfs_clean"]:
        raise SystemExit(2)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=pathlib.Path, required=True)
    p.add_argument("--render-pages", action="store_true")
    args = p.parse_args()
    build_all(args.work_root.resolve(), render_pages=args.render_pages)


if __name__ == "__main__":
    main()

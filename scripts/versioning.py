#!/usr/bin/env python3
"""Semantic versioning and SHA-256 artifact manifest utilities for CV-RBA-PINN."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import stat
import subprocess
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VERSION_FILE = REPO_ROOT / "VERSION"
SHA_MANIFEST = REPO_ROOT / "runs" / "manifest_sha256.json"
RESULTS_MANIFEST = REPO_ROOT / "runs" / "results_manifest.json"
SEMVER_RE = re.compile(r"^\s*v?(\d+)\.(\d+)\.(\d+)\s*$")

FROZEN_ARTIFACTS = (
    "runs/ref_grids/td_T15_adi_800x400.npz",
    "runs/ref_grids/slv_adi_800x400.npz",
    "runs/gates_report.json",
    "runs/final_report_log.json",
    "runs/summary.json",
    "runs/td_summary.json",
    "runs/tier2_summary.json",
    "runs/bates_pide_report.json",
    "runs/hedging_report.json",
    "runs/empirical_spx_hedging_report.json",
    "runs/diff_calibration_report.json",
    "runs/real_spx_report.json",
    "runs/spx_168day_rolling_report.json",
    "runs/wrds_optionmetrics_report.json",
    "runs/priority4_multiseed_and_alpha_report.json",
    "runs/real_data_accuracy_upgrade_summary.json",
    "runs/paper1_jcp_pde_report.json",
    "runs/paper2_jef_calibration_report.json",
    "runs/paper3_jbf_hedging_report.json",
)


def parse_semver(version_str: str) -> tuple[int, int, int]:
    m = SEMVER_RE.match(str(version_str or ""))
    if not m:
        raise ValueError(f"Invalid semantic version {version_str!r}; expected X.Y.Z")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def read_version(default: str = "1.0.0") -> str:
    if not VERSION_FILE.is_file():
        return default
    raw = VERSION_FILE.read_text(encoding="utf-8").strip()
    return ".".join(str(x) for x in parse_semver(raw)) if raw else default


def write_version(version_str: str) -> None:
    norm = ".".join(str(x) for x in parse_semver(version_str))
    tmp = VERSION_FILE.with_name(".VERSION.tmp")
    tmp.write_text(norm + "\n", encoding="utf-8")
    os.replace(tmp, VERSION_FILE)


def bump_version(part: str) -> str:
    major, minor, patch = parse_semver(read_version())
    if part == "patch":
        nxt = f"{major}.{minor}.{patch + 1}"
    elif part == "minor":
        nxt = f"{major}.{minor + 1}.0"
    elif part == "major":
        nxt = f"{major + 1}.0.0"
    else:
        raise ValueError(f"Unknown bump part: {part}")
    write_version(nxt)
    return nxt


def git_rev() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", False


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_manifest() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in FROZEN_ARTIFACTS:
        p = REPO_ROOT / rel
        if p.is_file():
            hashes[rel] = sha256_file(p)
    # Also include any extra ref_grids/*.npz discovered automatically
    ref_dir = REPO_ROOT / "runs" / "ref_grids"
    if ref_dir.is_dir():
        for npz in sorted(ref_dir.glob("*.npz")):
            rel = str(npz.relative_to(REPO_ROOT)).replace("\\", "/")
            hashes[rel] = sha256_file(npz)
    ordered = {k: hashes[k] for k in sorted(hashes)}
    SHA_MANIFEST.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")

    # Build structured results_manifest.json indexing all 4 manuscripts & artifact bundles
    sha, _ = git_rev()
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "code_version": read_version(),
        "git_rev": sha,
        "frozen_artifact_count": len(ordered),
        "manuscripts": {
            "monograph": {
                "title": "CV-RBA-PINN Comprehensive Monograph",
                "tex": "paper/main.tex",
                "elsarticle_tex": "paper/main_elsarticle.tex",
                "pdf": "paper/main.pdf",
                "elsarticle_pdf": "paper/main_elsarticle.pdf",
                "bib": "paper/references.bib",
                "verifier": "paper/verify_manuscripts.py",
                "primary_reports": [
                    "runs/final_report_log.json",
                    "runs/priority4_multiseed_and_alpha_report.json",
                    "runs/real_data_accuracy_upgrade_summary.json",
                ],
            },
            "paper1_jcp": {
                "target_journal": "Journal of Computational Physics",
                "tex": "paper/papers/paper1_pde_greeks.tex",
                "elsarticle_tex": "paper/papers/paper1_pde_greeks_elsarticle.tex",
                "pdf": "paper/papers/paper1_pde_greeks.pdf",
                "elsarticle_pdf": "paper/papers/paper1_pde_greeks_elsarticle.pdf",
                "bib": "paper/papers/refs_paper1.bib",
                "figures_dir": "paper/papers/figs_p1",
                "study_script": "scripts/studies/paper1_jcp_pde_study.py",
                "report_json": "runs/paper1_jcp_pde_report.json",
            },
            "paper2_jef": {
                "target_journal": "Journal of Empirical Finance",
                "tex": "paper/papers/paper2_spx_calibration.tex",
                "elsarticle_tex": "paper/papers/paper2_spx_calibration_elsarticle.tex",
                "pdf": "paper/papers/paper2_spx_calibration.pdf",
                "elsarticle_pdf": "paper/papers/paper2_spx_calibration_elsarticle.pdf",
                "bib": "paper/papers/refs_paper2.bib",
                "figures_dir": "paper/papers/figs_p2",
                "study_script": "scripts/studies/paper2_jef_calibration_study.py",
                "report_json": "runs/paper2_jef_calibration_report.json",
            },
            "paper3_jbf": {
                "target_journal": "Journal of Banking & Finance",
                "tex": "paper/papers/paper3_dynamic_hedging.tex",
                "elsarticle_tex": "paper/papers/paper3_dynamic_hedging_elsarticle.tex",
                "pdf": "paper/papers/paper3_dynamic_hedging.pdf",
                "elsarticle_pdf": "paper/papers/paper3_dynamic_hedging_elsarticle.pdf",
                "bib": "paper/papers/refs_paper3.bib",
                "figures_dir": "paper/papers/figs_p3",
                "study_script": "scripts/studies/paper3_jbf_hedging_study.py",
                "report_json": "runs/paper3_jbf_hedging_report.json",
            },
        },
        "manifests": {
            "sha256": "runs/manifest_sha256.json",
            "training_history": "runs/training_history_log.jsonl",
            "citation_audit": "citations/CITATION_AUDIT.md",
            "experiment_log": "EXPERIMENT_LOG.md",
        },
    }
    RESULTS_MANIFEST.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return ordered


def verify_manifest() -> int:
    if not SHA_MANIFEST.is_file():
        print(f"[FAIL] Missing manifest: {SHA_MANIFEST}", file=sys.stderr)
        return 1
    expected = json.loads(SHA_MANIFEST.read_text(encoding="utf-8"))
    failures = 0
    for rel, exp_hash in expected.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            print(f"[FAIL] Missing frozen artifact: {rel}", file=sys.stderr)
            failures += 1
            continue
        actual = sha256_file(p)
        if actual != exp_hash:
            print(f"[FAIL] SHA-256 mismatch on {rel}: expected {exp_hash[:12]} got {actual[:12]}", file=sys.stderr)
            failures += 1
    if failures:
        return 1
    print(f"[PASS] Verified SHA-256 checksums for {len(expected)}/{len(expected)} frozen reference grids and reports")
    return 0


def install_hooks() -> None:
    hook = REPO_ROOT / ".githooks" / "pre-push"
    if hook.is_file():
        hook.chmod(hook.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    subprocess.run(["git", "-C", str(REPO_ROOT), "config", "core.hooksPath", ".githooks"], check=True)
    print("[PASS] Configured core.hooksPath=.githooks")


def main() -> int:
    parser = argparse.ArgumentParser(description="CV-RBA-PINN versioning & artifact manifest utility.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    b = sub.add_parser("bump")
    b.add_argument("part", choices=("patch", "minor", "major"))
    sub.add_parser("freeze-manifest")
    sub.add_parser("verify-manifest")
    sub.add_parser("install-hooks")
    args = parser.parse_args()

    if args.cmd == "show":
        sha, dirty = git_rev()
        print(f"VERSION={read_version()} git={sha}{'-dirty' if dirty else ''}")
        return 0
    if args.cmd == "bump":
        print(f"Bumped VERSION -> {bump_version(args.part)}")
        return 0
    if args.cmd == "freeze-manifest":
        ordered = freeze_manifest()
        print(f"[PASS] Froze {len(ordered)} SHA-256 hashes -> {SHA_MANIFEST.name} & {RESULTS_MANIFEST.name}")
        return 0
    if args.cmd == "verify-manifest":
        return verify_manifest()
    if args.cmd == "install-hooks":
        install_hooks()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

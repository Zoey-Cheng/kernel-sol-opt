"""Repo-wide open-source cleanliness, link integrity, and single-source checks (F4)."""
from __future__ import annotations

import re
from pathlib import Path

from kernel_sol_opt import __version__

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_INTERNAL_TERMS = [
    r"\bmerlin\b",
    r"\barnold\b",
    r"\bhdfs\b",
    r"\blark\b",
    r"\bfeishu\b",
    r"\bmodelchef\b",
    r"\bveomni\b",
    r"\binvariant-kernel\b",
    r"\binvariant_kernel\b",
    r"\btako\b",
    r"\bqwen38\b",
    r"\bziyuncheng\b",
    r"\bczy_",
    r"\bCZY_",
    r"/Users/",
    r"byted\.org",
    r"bytedance\.us",
]

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _iter_repo_text_files() -> list[Path]:
    out = [ROOT / "README.md", ROOT / "README_zh.md", ROOT / "pyproject.toml"]
    for p in sorted((ROOT / "kernel_sol_opt").rglob("*")):
        if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".yml", ".json"):
            out.append(p)
    return out


def test_zero_internal_leaks_and_zero_cjk_repo_wide() -> None:
    leaks = []
    cjk_hits = []
    for fp in _iter_repo_text_files():
        text = fp.read_text(encoding="utf-8")
        rel = fp.relative_to(ROOT)
        for pat in FORBIDDEN_INTERNAL_TERMS:
            if re.search(pat, text, flags=re.IGNORECASE):
                leaks.append(f"{rel}: matched {pat}")
        # Allow Chinese inside README_zh.md and the 4-char language link inside README.md
        check_text = text.replace("[简体中文](README_zh.md)", "") if fp.name == "README.md" else text
        if fp.name != "README_zh.md" and CJK_RE.search(check_text):
            cjk_hits.append(str(rel))
    assert not leaks, f"Internal term leaks: {leaks}"
    assert not cjk_hits, f"CJK text found in English OSS files: {cjk_hits}"


def test_single_source_specs_and_version_sync() -> None:
    assert not (ROOT / "hardware").exists(), "Duplicate hardware/ directory must not exist"
    assert not (ROOT / "contracts").exists(), "Obsolete contracts/ directory must not exist"
    assert (ROOT / "kernel_sol_opt" / "data" / "gpu_specs.yaml").is_file()
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in pyproj


def test_skill_frontmatter_and_relative_links() -> None:
    skills_dir = ROOT / "kernel_sol_opt" / "skills"
    skill_dirs = sorted(p for p in skills_dir.iterdir() if p.is_dir())
    assert [p.name for p in skill_dirs] == ["gpu-profiler-triage", "kso-optimize"]
    md_files = sorted(skills_dir.rglob("*.md"))
    assert len(md_files) == 7  # 4 in kso-optimize + 3 in gpu-profiler-triage

    for sd in skill_dirs:
        sm = sd / "SKILL.md"
        text = sm.read_text(encoding="utf-8")
        assert text.startswith("---\n")
        assert f"name: {sd.name}" in text
        assert len(text.splitlines()) <= 100

    for md in md_files:
        text = md.read_text(encoding="utf-8")
        for m in MD_LINK_RE.finditer(text):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#")):
                continue
            target = (md.parent / href.split("#")[0]).resolve()
            assert target.is_file(), f"Broken link in {md.relative_to(ROOT)} -> {href}"

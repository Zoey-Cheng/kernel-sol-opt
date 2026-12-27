ti xi"""Packaged skills & hook installer (`kso install`) with resolved paths [F6, R2-4]."""
from __future__ import annotations

import json
import shutil
from importlib import resources
from pathlib import Path
from typing import Any

SKILL_NAMES = ("kso-optimize", "gpu-profiler-triage")

TARGET_ROOTS = {
    "claude": Path.home() / ".claude" / "skills",
    "antigravity": Path.home() / ".gemini" / "config" / "skills",
    "agents": Path.home() / ".agents" / "skills",
}


def _copy_traversable(src: Any, dst: Path) -> None:
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for child in src.iterdir():
            _copy_traversable(child, dst / child.name)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())


def install_skills(
    target: str = "all",
    custom_dir: Path | str | None = None,
    with_hooks: bool = False,
) -> dict[str, Any]:
    if custom_dir:
        roots = [Path(custom_dir).expanduser().resolve()]
    elif target == "all":
        roots = [p.resolve() for p in TARGET_ROOTS.values()]
    elif target in TARGET_ROOTS:
        roots = [TARGET_ROOTS[target].resolve()]
    else:
        raise ValueError(f"Unknown target '{target}'. Expected one of: {list(TARGET_ROOTS)} or 'all'")

    pkg_skills = resources.files("kernel_sol_opt").joinpath("skills")
    installed_paths: list[str] = []
    for root in roots:
        for name in SKILL_NAMES:
            dst = root / name
            if dst.exists():
                shutil.rmtree(dst)
            _copy_traversable(pkg_skills.joinpath(name), dst)
            installed_paths.append(str(dst))

    hook_info: dict[str, Any] | None = None
    if with_hooks:
        hook_dst = (roots[0].parent / "kso_hooks" / "stop_guard.py").resolve()
        hook_src = resources.files("kernel_sol_opt").joinpath("hooks").joinpath("stop_guard.py")
        hook_dst.parent.mkdir(parents=True, exist_ok=True)
        hook_dst.write_bytes(hook_src.read_bytes())
        hook_dst.chmod(0o755)
        hook_info = {
            "stop_guard_path": str(hook_dst),
            "claude_code_snippet": {"hooks": {"Stop": [{"matcher": "", "hooks": [{"type": "command", "command": f"python3 {hook_dst}"}]}]}},
            "antigravity_snippet": {"hooks": {"PostAgentTurn": [{"command": f"python3 {hook_dst}"}]}},
        }
    return {"installed": installed_paths, "hooks": hook_info}

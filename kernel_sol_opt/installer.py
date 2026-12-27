"""Packaged skills & hook installer (`kso install`) with resolved paths [F6, R2-4]."""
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
        hooks_dir = (roots[0].parent / "kso_hooks").resolve()
        hooks_dir.mkdir(parents=True, exist_ok=True)
        stop_dst = hooks_dir / "stop_guard.py"
        ctx_dst = hooks_dir / "context_guard.py"
        for name, dst in (("stop_guard.py", stop_dst), ("context_guard.py", ctx_dst)):
            src = resources.files("kernel_sol_opt").joinpath("hooks").joinpath(name)
            dst.write_bytes(src.read_bytes())
            dst.chmod(0o755)
        hook_info = {
            "stop_guard_path": str(stop_dst),
            "context_guard_path": str(ctx_dst),
            "claude_code_snippet": {
                "hooks": {
                    "Stop": [{"matcher": "", "hooks": [{"type": "command", "command": f"python3 {stop_dst}"}]}],
                    "PreCompact": [{"matcher": "", "hooks": [{"type": "command", "command": f"python3 {ctx_dst}"}]}],
                    "SessionStart": [{"matcher": "", "hooks": [{"type": "command", "command": f"python3 {ctx_dst}"}]}],
                }
            },
            "antigravity_snippet": {
                "hooks": {
                    "PreInvocation": [{"command": f"python3 {ctx_dst}"}],
                    "PostAgentTurn": [{"command": f"python3 {stop_dst}"}],
                }
            },
        }
    return {"installed": installed_paths, "hooks": hook_info}

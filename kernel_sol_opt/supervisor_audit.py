#!/usr/bin/env python3
"""多工作树红线静态巡检器（0-ULP 禁区 + 禁合成样本 + 实时轮次盘点）。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess


DANGER_FWD_PATTERNS = [
    (r"atomicAdd\s*\(", "Forward path may introduce non-deterministic atomicAdd"),
    (r"multimem\.ld_reduce", "Forward path may introduce hardware-unordered multimem.ld_reduce"),
    (r"torch\.randn\b", "torch.randn detected (verify not synthetic acceptance fallback)"),
    (r"allclose\s*\(", "allclose detected (verify only backward tolerance, not forward 0-ULP)"),
]


def _run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (p.stdout or "").strip()


def audit_worktree(name: str, wt: Path) -> str:
    if not wt.exists():
        return f"wt[{name}]: missing ({wt})"
    head = _run(["git", "-C", str(wt), "log", "-1", "--oneline"])
    st = _run(["git", "-C", str(wt), "status", "-sb"])
    dirty_cnt = max(0, len(st.splitlines()) - 1)
    diff_txt = _run(["git", "-C", str(wt), "diff", "HEAD~1..HEAD", "--", "src/"])
    diff_txt += "\n" + _run(["git", "-C", str(wt), "diff", "--", "src/"])
    flags: list[str] = []
    cur_file = ""
    for line in diff_txt.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        if "bwd" in cur_file.lower() or "backward" in cur_file.lower():
            continue
        for pat, desc in DANGER_FWD_PATTERNS:
            if re.search(pat, line):
                flags.append(f"{cur_file}: {desc}")
    uniq = sorted(set(flags))[:3]
    flag_s = " | ALERT: " + "; ".join(uniq) if uniq else " | CLEAN"
    return f"wt[{name}]: HEAD={head[:52]} | dirty={dirty_cnt}{flag_s}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit multiple kernel optimization git worktrees for 0-ULP red lines.")
    ap.add_argument("--worktree", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--live-dir", type=Path, help="Optional live_rounds directory to summarize")
    args = ap.parse_args()

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"[SOL Audit {now}]")
    for spec in args.worktree:
        if "=" in spec:
            name, path_s = spec.split("=", 1)
            print(audit_worktree(name, Path(path_s)))
    if args.live_dir and args.live_dir.exists():
        parts = []
        for sub in sorted(args.live_dir.iterdir()):
            if not sub.is_dir():
                continue
            sums = sorted(sub.glob("*_latest_summary.json"))
            items = []
            for s in sums:
                try:
                    obj = json.loads(s.read_text(encoding="utf-8"))
                    items.append(f"{obj.get('gpu')}:R{obj.get('round')}({obj.get('verdict')})")
                except Exception:
                    continue
            parts.append(f"{sub.name}=[{', '.join(items) or '0'}]")
        print("live_rounds: " + (" | ".join(parts) if parts else "empty"))


if __name__ == "__main__":
    main()

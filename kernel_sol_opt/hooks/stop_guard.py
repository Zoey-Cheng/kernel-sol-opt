#!/usr/bin/env python3
"""Multi-window optional stop reminder hook for Claude Code / Antigravity [F6, B1, R2-3].

Reads all state files under `KSO_RUNS_DIR` (default `./kso_runs`) or `KSO_CONFIG` (`kso.yaml`),
and warns whenever ANY active window has not passed BOTH S2 clearing AND S3 L0-L4 gates.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _discover_state_files() -> list[Path]:
    explicit = os.environ.get("KSO_STATE_FILE")
    if explicit:
        p = Path(explicit)
        return [p] if p.is_file() else []
    runs_dir = Path(os.environ.get("KSO_RUNS_DIR", "./kso_runs"))
    if runs_dir.is_dir():
        return sorted(runs_dir.glob("state*.json"))
    return []


def main() -> int:
    files = _discover_state_files()
    if not files:
        return 0
    unfinished = []
    for fp in files:
        try:
            st = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not bool(st.get("allow_gpu_release", False)):
            summ = st.get("summary", {})
            unfinished.append(
                f"{st.get('window_tag', fp.stem)}: stage={st.get('stage')} "
                f"cleared={summ.get('cleared', 0)}/{summ.get('total', 0)} "
                f"s3_passed={summ.get('s3_passed', False)}"
            )
    if unfinished:
        msg = "Active KSO windows not ready for GPU release: " + "; ".join(unfinished) + ". Run `kso check-stop` or `kso lease handoff`."
        print(json.dumps({"continue": True, "systemMessage": msg}))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

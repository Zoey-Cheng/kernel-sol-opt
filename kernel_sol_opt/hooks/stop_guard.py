#!/usr/bin/env python3
"""Multi-window optional stop reminder hook for Claude Code / Antigravity (stdlib-only).

Reads stdin payload and runtime session env vars to isolate per-session windows:
- Never blocks exit because of unrelated sibling windows owned by other runtime sessions.
- Allows clean exit (EXIT=0) when the current session's window is fenced for handoff.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def _read_stdin_json() -> dict[str, Any]:
    if sys.stdin.isatty():
        return {}
    raw = sys.stdin.read().strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _discover_state_files(payload: dict[str, Any]) -> list[Path]:
    explicit = os.environ.get("KSO_STATE_FILE")
    if explicit:
        p = Path(explicit)
        return [p] if p.is_file() else []
    runs_dir = Path(os.environ.get("KSO_RUNS_DIR") or (Path(str(payload.get("cwd") or ".")) / "kso_runs"))
    if runs_dir.is_dir():
        return sorted(runs_dir.glob("state*.json"))
    return []


def _current_runtime_ids(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    rt_sid = (
        str(
            payload.get("conversationId")
            or payload.get("session_id")
            or os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
            or os.environ.get("CLAUDE_SESSION_ID")
            or os.environ.get("KSO_RUNTIME_SESSION_ID")
            or ""
        ).strip()
        or None
    )
    logical_sid = os.environ.get("KSO_SESSION_ID", "").strip() or None
    return rt_sid, logical_sid


def _belongs_to_caller(lease: dict[str, Any], rt_sid: str | None, logical_sid: str | None) -> bool:
    lease_rt = str(lease.get("runtime_session_id") or "").strip() or None
    lease_logical = str(lease.get("session_id") or "").strip() or None
    if rt_sid and lease_rt:
        return lease_rt == rt_sid
    if logical_sid and lease_logical:
        return lease_logical == logical_sid
    # When neither runtime nor logical ID is bound, keep backward-compatible check
    return not (rt_sid and lease_rt)


def main() -> int:
    payload = _read_stdin_json()
    files = _discover_state_files(payload)
    if not files:
        return 0
    rt_sid, logical_sid = _current_runtime_ids(payload)
    unfinished = []
    for fp in files:
        try:
            st = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if bool(st.get("allow_gpu_release", False)):
            continue
        lease = st.get("lease") or {}
        if not _belongs_to_caller(lease, rt_sid, logical_sid):
            continue
        # Cleanly release the old session once fenced for successor handoff
        if lease.get("fenced") and lease.get("handoff_pending"):
            continue
        summ = st.get("summary", {})
        unfinished.append(
            f"{st.get('window_tag', fp.stem)}: stage={st.get('stage')} "
            f"cleared={summ.get('cleared', 0)}/{summ.get('total', 0)} "
            f"s3_passed={summ.get('s3_passed', False)}"
        )
    if unfinished:
        msg = (
            "Active KSO windows not ready for GPU release: "
            + "; ".join(unfinished)
            + ". Run `kso check-stop` or `kso handoff execute`."
        )
        print(json.dumps({"continue": True, "systemMessage": msg}))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

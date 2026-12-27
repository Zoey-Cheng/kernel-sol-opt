#!/usr/bin/env python3
"""Stdlib-only context-health monitor hook for Antigravity and Claude Code.

Non-intrusive: NEVER spawns successor sessions mid-turn.
- Antigravity `PreInvocation`: parses transcript.jsonl incrementally, emits compact context meter
  on invocationNum == 0 (`metadata.user_markdown`) and injects a rotation reminder via
  `systemMessage` whenever compactions, tokens, or steps cross configured thresholds.
- Claude Code `PreCompact` / `SessionStart`: persists `transcript_path` sidecar for CLI discovery
  (`kso handoff status`) and emits a rotation / claim reminder via `systemMessage`.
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


def _runs_dir(payload: dict[str, Any]) -> Path:
    env_dir = os.environ.get("KSO_RUNS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cwd = payload.get("cwd") or os.getcwd()
    cand = Path(str(cwd)) / "kso_runs"
    return cand.resolve()


def _resolve_transcript(payload: dict[str, Any]) -> tuple[Path | None, str]:
    tp = payload.get("transcript_path") or payload.get("transcriptPath")
    if tp and Path(str(tp)).is_file():
        rt = "claude" if "transcript_path" in payload else "antigravity"
        return Path(str(tp)), rt

    ad = payload.get("artifactDirectoryPath")
    if ad:
        cand = Path(str(ad)) / ".system_generated" / "logs" / "transcript.jsonl"
        if cand.is_file():
            return cand, "antigravity"

    cid = payload.get("conversationId") or os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
    if cid:
        cand = Path.home() / ".gemini" / "antigravity" / "brain" / str(cid) / ".system_generated" / "logs" / "transcript.jsonl"
        if cand.is_file():
            return cand, "antigravity"
    return None, "unknown"


def _write_claude_sidecar(runs_dir: Path, payload: dict[str, Any]) -> None:
    tp = payload.get("transcript_path")
    sid = payload.get("session_id") or os.environ.get("CLAUDE_SESSION_ID")
    if not tp or not sid:
        return
    try:
        runs_dir.mkdir(parents=True, exist_ok=True)
        sc = runs_dir / f".kso_claude_session_{sid}.json"
        sc.write_text(json.dumps({"session_id": str(sid), "transcript_path": str(tp)}, indent=2), encoding="utf-8")
    except Exception:
        pass


def _scan_transcript(path: Path) -> dict[str, int]:
    steps = 0
    compactions = 0
    last_ctx = 0
    peak_ctx = 0
    seen_ids: set[str] = set()
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                otype = str(obj.get("type", ""))
                if otype == "PLANNER_RESPONSE" or "CHECKPOINT" in otype.upper():
                    if "CHECKPOINT" in otype.upper():
                        compactions += 1
                    if otype == "PLANNER_RESPONSE":
                        steps += 1
                        ctx = int(obj.get("input_tokens") or 0) + int(obj.get("cache_read_tokens") or 0)
                        if ctx > 0:
                            last_ctx = ctx
                            peak_ctx = max(peak_ctx, ctx)
                    continue
                if obj.get("isSidechain") is True:
                    continue
                if str(obj.get("subtype", "")) == "compact_boundary" or obj.get("isCompactSummary") is True or otype == "summary":
                    compactions += 1
                    continue
                msg = obj.get("message")
                if isinstance(msg, dict) and (otype == "assistant" or msg.get("role") == "assistant"):
                    usage = msg.get("usage")
                    if isinstance(usage, dict):
                        dk = str(msg.get("id") or obj.get("requestId") or "")
                        if not dk or dk not in seen_ids:
                            if dk:
                                seen_ids.add(dk)
                            steps += 1
                        ctx = (
                            int(usage.get("input_tokens") or 0)
                            + int(usage.get("cache_read_input_tokens") or 0)
                            + int(usage.get("cache_creation_input_tokens") or 0)
                        )
                        if ctx > 0:
                            last_ctx = ctx
                            peak_ctx = max(peak_ctx, ctx)
    except Exception:
        pass
    return {"steps": steps, "compactions": compactions, "last_ctx": last_ctx, "peak_ctx": peak_ctx}


def _matching_active_window(runs_dir: Path, rt_sid: str | None) -> str | None:
    if not runs_dir.is_dir():
        return None
    for fp in sorted(runs_dir.glob("state*.json")):
        try:
            st = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if st.get("campaign_status") == "COMPLETED":
            continue
        lease = st.get("lease") or {}
        if rt_sid and lease.get("runtime_session_id") and lease.get("runtime_session_id") != rt_sid:
            continue
        return str(st.get("window_tag") or fp.stem)
    return None


def main() -> int:
    payload = _read_stdin_json()
    runs_dir = _runs_dir(payload)
    hook_event = str(payload.get("hook_event_name") or "")
    rt_sid = str(
        payload.get("conversationId")
        or payload.get("session_id")
        or os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
        or os.environ.get("CLAUDE_SESSION_ID")
        or ""
    ).strip() or None

    if "transcript_path" in payload:
        _write_claude_sidecar(runs_dir, payload)

    max_comp = int(os.environ.get("KSO_MAX_COMPACTIONS", "4"))
    hard_ctx = int(os.environ.get("KSO_HARD_CTX", "440000"))
    max_steps = int(os.environ.get("KSO_MAX_STEPS", "1200"))

    tp, rt = _resolve_transcript(payload)
    win = _matching_active_window(runs_dir, rt_sid)
    if not win and not hook_event:
        return 0

    metrics = _scan_transcript(tp) if tp else {"steps": 0, "compactions": 0, "last_ctx": 0, "peak_ctx": 0}
    over = (
        metrics["compactions"] >= max_comp
        or metrics["last_ctx"] >= hard_ctx
        or metrics["steps"] >= max_steps
        or hook_event == "PreCompact"
    )

    out: dict[str, Any] = {"continue": True}
    if over and win:
        out["systemMessage"] = (
            f"KSO context rotation threshold reached for window '{win}' "
            f"(compactions={metrics['compactions']}/{max_comp}, ctx={metrics['last_ctx']//1000}K, steps={metrics['steps']}). "
            f"At the next safe boundary (do not kill detached remote GPU jobs), run "
            f"`kso handoff execute --config kso.yaml --window {win} --session <id> --allow-dirty`."
        )
    elif hook_event == "SessionStart" and win:
        out["systemMessage"] = (
            f"Active KSO window '{win}' detected. Run `kso lease claim` (if handed off) and `kso next` before editing."
        )

    if rt == "antigravity" and int(payload.get("invocationNum", -1)) == 0 and metrics["steps"] > 0:
        out["metadata"] = {
            "user_markdown": (
                f"KSO context: {metrics['last_ctx']//1000}K tok (peak {metrics['peak_ctx']//1000}K) | "
                f"steps={metrics['steps']} | compactions={metrics['compactions']}/{max_comp}"
            )
        }

    if len(out) > 1:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

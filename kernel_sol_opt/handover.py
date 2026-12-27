"""Context-health monitoring, detached in-flight GPU job tracking, and fenced auto-handover.

Implements the hardened v0.4.0 rotation contract:
- Incremental byte-offset JSONL parsing for Antigravity and Claude Code transcripts.
- Monotonic generation + fenced lease + 96-bit handoff_token (never auto-unfences on TTL).
- Non-disruptive handoff of detached remote GPU jobs (with --allow-dirty patch capture or --wip-commit).
- Pluggable runtime spawner with mandatory explicit model (Antigravity) and idempotent tag verification.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kernel_sol_opt.config import get_session_config, get_window, resolve_cfg_path
from kernel_sol_opt.state import (
    EXIT_CONTRACT_OR_GATE,
    EXIT_LEASE_CONFLICT,
    EXIT_OK,
    KsoStateError,
    _atomic_write,
    _check_contract_integrity,
    _classify_inflight_jobs,
    _kso_ignore_paths,
    _now_iso,
    _now_ts,
    _require_lease,
    detect_runtime_session_id,
    git_snapshot,
    load_state,
    state_lock,
    state_path_for_window,
    worktree_for_window,
)

EXIT_WARN_ROTATE = 10
EXIT_MUST_ROTATE = 11
EXIT_COOLDOWN_OR_CAP = 12

VALID_JOB_KINDS = ("bench", "ncu", "nsys", "gate", "keepalive")
VALID_JOB_STATUSES = ("dispatched", "running", "completed", "failed", "cancelled", "stale_check_required")


def _runs_dir(cfg: dict[str, Any]) -> Path:
    rd = resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./kso_runs"))
    assert rd is not None
    rd.mkdir(parents=True, exist_ok=True)
    return rd


def _detect_runtime(cfg_runtime: str, transcript: Path | None) -> str:
    rt = str(cfg_runtime or "auto").lower()
    if rt != "auto":
        return rt
    if os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or os.environ.get("ANTIGRAVITY_LS_ADDRESS"):
        return "antigravity"
    if os.environ.get("CLAUDE_SESSION_ID") or os.environ.get("CLAUDE_PROJECT_DIR"):
        return "claude"
    if transcript is not None:
        s = str(transcript)
        if ".gemini/antigravity" in s or "transcript.jsonl" in s:
            return "antigravity"
        if ".claude" in s:
            return "claude"
    return "manual"


def _discover_transcript(
    runs_dir: Path,
    runtime: str,
    explicit_path: str | None = None,
    runtime_session_id: str | None = None,
) -> Path | None:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        return p if p.is_file() else None

    cid = runtime_session_id or detect_runtime_session_id()
    if runtime in ("antigravity", "auto") and cid:
        cand = Path.home() / ".gemini" / "antigravity" / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if cand.is_file():
            return cand

    # Claude Code sidecar written by context_guard hook when transcript_path is passed via stdin
    if cid:
        sc = runs_dir / f".kso_claude_session_{cid}.json"
        if sc.is_file():
            try:
                tp = json.loads(sc.read_text(encoding="utf-8")).get("transcript_path")
                if tp and Path(tp).is_file():
                    return Path(tp)
            except Exception:
                pass
    sidecars = sorted(runs_dir.glob(".kso_claude_session_*.json"), key=lambda x: x.stat().st_mtime, reverse=True)
    for sc in sidecars:
        try:
            tp = json.loads(sc.read_text(encoding="utf-8")).get("transcript_path")
            if tp and Path(tp).is_file():
                return Path(tp)
        except Exception:
            continue
    return None


def _load_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def parse_transcript_incremental(
    transcript_path: Path,
    runtime_hint: str,
    cache_path: Path,
    cache_key: str,
) -> dict[str, Any]:
    """Incrementally parse Antigravity or Claude Code JSONL transcripts with byte-offset caching."""
    cache = _load_cache(cache_path)
    entry = cache.get(cache_key)
    st_size = transcript_path.stat().st_size

    if (
        isinstance(entry, dict)
        and entry.get("path") == str(transcript_path)
        and int(entry.get("offset", 0)) <= st_size
    ):
        offset = int(entry.get("offset", 0))
        steps = int(entry.get("steps", 0))
        compactions = int(entry.get("compactions", 0))
        last_ctx = int(entry.get("last_ctx_tokens", 0))
        peak_ctx = int(entry.get("peak_ctx_tokens", 0))
        seen_ids = set(entry.get("seen_ids", [])[-2000:])
    else:
        offset = 0
        steps = 0
        compactions = 0
        last_ctx = 0
        peak_ctx = 0
        seen_ids = set()

    with transcript_path.open("rb") as fh:
        fh.seek(offset)
        chunk = fh.read()
    last_nl = chunk.rfind(b"\n")
    if last_nl >= 0:
        valid_bytes = chunk[: last_nl + 1]
        new_offset = offset + last_nl + 1
        for raw_line in valid_bytes.splitlines():
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line.decode("utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue

            # Format 1: Antigravity transcript.jsonl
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

            # Format 2: Claude Code JSONL (filter sidechain subagent records & deduplicate by message.id/requestId)
            if obj.get("isSidechain") is True:
                continue
            subtype = str(obj.get("subtype", ""))
            if subtype == "compact_boundary" or obj.get("isCompactSummary") is True or otype == "summary":
                compactions += 1
                continue
            msg = obj.get("message")
            if isinstance(msg, dict) and (otype == "assistant" or msg.get("role") == "assistant"):
                usage = msg.get("usage")
                if isinstance(usage, dict):
                    dedup_key = str(msg.get("id") or obj.get("requestId") or "")
                    if not dedup_key or dedup_key not in seen_ids:
                        if dedup_key:
                            seen_ids.add(dedup_key)
                        steps += 1
                    ctx = (
                        int(usage.get("input_tokens") or 0)
                        + int(usage.get("cache_read_input_tokens") or 0)
                        + int(usage.get("cache_creation_input_tokens") or 0)
                    )
                    if ctx > 0:
                        last_ctx = ctx
                        peak_ctx = max(peak_ctx, ctx)
    else:
        new_offset = offset

    cache[cache_key] = {
        "path": str(transcript_path),
        "offset": new_offset,
        "steps": steps,
        "compactions": compactions,
        "last_ctx_tokens": last_ctx,
        "peak_ctx_tokens": peak_ctx,
        "seen_ids": list(seen_ids)[-2000:],
    }
    _atomic_write(cache_path, cache)
    return {
        "source": "transcript",
        "runtime_hint": runtime_hint,
        "transcript_path": str(transcript_path),
        "steps": steps,
        "compactions": compactions,
        "last_ctx_tokens": last_ctx,
        "peak_ctx_tokens": peak_ctx,
    }


def _parse_iso_ts(ts_str: str | None) -> float:
    if not ts_str:
        return 0.0
    try:
        return datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def inspect_session_health(
    cfg: dict[str, Any],
    window_tag: str,
    transcript_path: str | None = None,
    runtime_session_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate context-health & rotation readiness for a window without mutating state."""
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    scfg = get_session_config(cfg, window_tag)
    runs_dir = _runs_dir(cfg)
    lease = state.get("lease") or {}
    gen = max(1, int(lease.get("generation", 1)))
    rt_sid = runtime_session_id or lease.get("runtime_session_id") or detect_runtime_session_id()
    tpath = _discover_transcript(runs_dir, scfg["runtime"], explicit_path=transcript_path, runtime_session_id=rt_sid)
    runtime = _detect_runtime(scfg["runtime"], tpath)

    if tpath is not None:
        ckey = f"{window_tag}::g{gen}::{rt_sid or 'unknown'}"
        metrics = parse_transcript_incremental(tpath, runtime, runs_dir / ".kso_transcript_cache.json", ckey)
    else:
        metrics = {
            "source": "audit_log_fallback",
            "runtime_hint": runtime,
            "transcript_path": None,
            "steps": len(state.get("audit_log") or []),
            "compactions": 0,
            "last_ctx_tokens": 0,
            "peak_ctx_tokens": 0,
        }

    rotations = len(state.get("session_history") or [])
    acquired_ts = _parse_iso_ts(lease.get("acquired_at"))
    elapsed_sec = max(0.0, _now_ts() - acquired_ts) if acquired_ts > 0 else float(scfg["min_cooldown_sec"])

    reasons: list[str] = []
    status = "OK"
    exit_code = EXIT_OK

    if metrics["compactions"] >= int(scfg["max_compactions"]):
        reasons.append(f"compactions={metrics['compactions']} >= {scfg['max_compactions']}")
        status = "MUST_ROTATE"
        exit_code = EXIT_MUST_ROTATE
    elif metrics["last_ctx_tokens"] >= int(scfg["hard_ctx_tokens"]):
        reasons.append(f"last_ctx={metrics['last_ctx_tokens']} >= {scfg['hard_ctx_tokens']}")
        status = "MUST_ROTATE"
        exit_code = EXIT_MUST_ROTATE
    elif metrics["steps"] >= int(scfg["max_steps"]):
        reasons.append(f"steps={metrics['steps']} >= {scfg['max_steps']}")
        status = "MUST_ROTATE"
        exit_code = EXIT_MUST_ROTATE
    elif metrics["last_ctx_tokens"] >= int(scfg["warn_ctx_tokens"]) or metrics["compactions"] >= max(1, int(scfg["max_compactions"]) - 1):
        reasons.append(f"approaching threshold (compactions={metrics['compactions']}, ctx={metrics['last_ctx_tokens']})")
        status = "WARN_ROTATE"
        exit_code = EXIT_WARN_ROTATE

    cooldown_blocked = False
    cap_blocked = False
    if status == "MUST_ROTATE":
        if rotations >= int(scfg["max_rotations"]):
            cap_blocked = True
            reasons.append(f"max_rotations cap reached ({rotations}/{scfg['max_rotations']})")
            status = "BLOCKED_BY_CAP"
            exit_code = EXIT_COOLDOWN_OR_CAP
        elif (
            metrics["steps"] < int(scfg["min_steps_before_rotate"])
            and elapsed_sec < float(scfg["min_cooldown_sec"])
        ):
            cooldown_blocked = True
            reasons.append(
                f"cooldown guard active (steps={metrics['steps']}<{scfg['min_steps_before_rotate']} "
                f"and elapsed={int(elapsed_sec)}s<{scfg['min_cooldown_sec']}s)"
            )
            status = "BLOCKED_BY_COOLDOWN"
            exit_code = EXIT_COOLDOWN_OR_CAP

    pending_jobs, active_keepalives = _classify_inflight_jobs(state)
    return {
        "window_tag": window_tag,
        "generation": gen,
        "runtime": runtime,
        "status": status,
        "exit_code": exit_code,
        "reasons": reasons,
        "metrics": metrics,
        "rotations_used": rotations,
        "max_rotations": int(scfg["max_rotations"]),
        "elapsed_sec": int(elapsed_sec),
        "cooldown_blocked": cooldown_blocked,
        "cap_blocked": cap_blocked,
        "fenced": bool(lease.get("fenced")),
        "handoff_pending": bool(lease.get("handoff_pending")),
        "campaign_status": state.get("campaign_status"),
        "pending_inflight_jobs": len(pending_jobs),
        "active_keepalives": len(active_keepalives),
        "thresholds": {
            "max_compactions": int(scfg["max_compactions"]),
            "warn_ctx_tokens": int(scfg["warn_ctx_tokens"]),
            "hard_ctx_tokens": int(scfg["hard_ctx_tokens"]),
            "max_steps": int(scfg["max_steps"]),
        },
    }


def manage_inflight_job(
    cfg: dict[str, Any],
    window_tag: str,
    action: str,
    session_id: str | None = None,
    job_id: str | None = None,
    target_key: str | None = None,
    gpu: str | None = None,
    kind: str = "bench",
    host: str = "",
    handle: str = "",
    code_ref: str = "",
    hypothesis_id: str = "",
    poll_cmd: str = "",
    collect_cmd: str = "",
    result_path: str = "",
    timeout_sec: int = 3600,
    status: str = "running",
    note: str = "",
) -> dict[str, Any]:
    """Track detached remote GPU jobs in state_<window>.json for non-disruptive handoff."""
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        if action == "list":
            harvestable, keepalives = _classify_inflight_jobs(state)
            return {
                "window_tag": window_tag,
                "pending_inflight_jobs": harvestable,
                "active_keepalives": keepalives,
                "all_jobs": state.get("inflight_jobs") or {},
            }

        _require_lease(state, session_id, auto_renew=True)
        jobs = state.setdefault("inflight_jobs", {})
        gen = max(1, int((state.get("lease") or {}).get("generation", 1)))

        if action == "register":
            if not job_id:
                raise KsoStateError("kso handoff job register requires --job-id")
            k = str(kind).lower()
            if k not in VALID_JOB_KINDS:
                raise KsoStateError(f"Invalid job kind '{k}'; expected one of {VALID_JOB_KINDS}")
            if k != "keepalive" and not (code_ref or hypothesis_id or result_path):
                raise KsoStateError(
                    "Harvestable GPU job requires at least one of --code-ref, --hypothesis-id, or --result-path"
                )
            jobs[job_id] = {
                "job_id": job_id,
                "target_key": target_key or None,
                "gpu": (gpu or "").lower() or None,
                "kind": k,
                "host": host,
                "handle": handle,
                "code_ref": code_ref,
                "hypothesis_id": hypothesis_id,
                "poll_cmd": poll_cmd,
                "collect_cmd": collect_cmd,
                "result_path": result_path,
                "started_at": _now_iso(),
                "started_ts": _now_ts(),
                "timeout_sec": int(timeout_sec),
                "status": "running",
                "owner_generation": gen,
                "note": note,
            }
        elif action in ("update", "complete"):
            if not job_id or job_id not in jobs:
                raise KsoStateError(f"In-flight job '{job_id}' not found")
            rec = jobs[job_id]
            new_st = "completed" if action == "complete" else str(status).lower()
            if new_st not in VALID_JOB_STATUSES:
                raise KsoStateError(f"Invalid job status '{new_st}'; expected one of {VALID_JOB_STATUSES}")
            rec["status"] = new_st
            rec["updated_at"] = _now_iso()
            if result_path:
                rec["result_path"] = result_path
            if note:
                rec["note"] = note
        else:
            raise KsoStateError(f"Unknown job action: {action}")

        state.setdefault("audit_log", []).append(
            {"at": _now_iso(), "event": f"inflight_job_{action}", "job_id": job_id, "generation": gen}
        )
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return {"window_tag": window_tag, "action": action, "job": jobs[job_id]}


def _capture_dirty_patch(worktree: Path, patch_path: Path) -> dict[str, Any]:
    diff_res = subprocess.run(["git", "-C", str(worktree), "diff", "HEAD"], capture_output=True, text=True)
    untracked = subprocess.run(
        ["git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
    )
    content = diff_res.stdout
    if untracked.stdout.strip():
        content += "\n# Untracked files:\n" + "\n".join(f"# {u}" for u in untracked.stdout.splitlines() if u.strip()) + "\n"
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(content, encoding="utf-8")
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {"patch_path": str(patch_path), "sha256": sha, "bytes": len(content.encode("utf-8"))}


def _read_recent_dead_ends(cfg: dict[str, Any], window_tag: str, limit: int = 8) -> list[str]:
    dp = resolve_cfg_path(cfg, cfg.get("paths", {}).get("dead_ends_file", "./kso_runs/dead_ends.jsonl"))
    if not dp or not dp.is_file():
        return []
    out: list[str] = []
    for raw in dp.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if obj.get("window_tag") and obj.get("window_tag") != window_tag:
            continue
        out.append(f"{obj.get('target_id', '?')}::{obj.get('gpu', '?')}: {obj.get('hypothesis', obj.get('reason', 'dead-end'))}")
    return out[-limit:]


def _archive_old_handoffs(runs_dir: Path, window_tag: str, keep_names: set[str]) -> list[str]:
    arch_dir = runs_dir / "archive"
    moved: list[str] = []
    for pat in (f"handoff_{window_tag}_g*.md", f"handoff_prompt_{window_tag}_g*.md", f"handoff_{window_tag}_g*.patch"):
        for fp in sorted(runs_dir.glob(pat)):
            if fp.name in keep_names:
                continue
            arch_dir.mkdir(parents=True, exist_ok=True)
            dst = arch_dir / fp.name
            shutil.move(str(fp), str(dst))
            moved.append(str(dst))
    return moved


def _build_handoff_docs(
    cfg: dict[str, Any],
    state: dict[str, Any],
    next_gen: int,
    token: str,
    snap: dict[str, Any],
    patch_info: dict[str, Any] | None,
    reason: str,
    handoff_doc_path: Path,
) -> tuple[str, str]:
    win = state["window_tag"]
    wt = state.get("worktree", ".")
    summ = state.get("summary") or {}
    pending_jobs, active_keepalives = _classify_inflight_jobs(state)
    matrix = state.get("target_matrix") or {}

    active_lines: list[str] = []
    locked_cnt = 0
    for k, rec in sorted(matrix.items()):
        if rec.get("status") in ("LOCKED", "BLOCKED_EXTERNAL"):
            locked_cnt += 1
            continue
        tried = ", ".join(str(x) for x in (rec.get("hypotheses_tried") or [])[-4:]) or "none"
        active_lines.append(
            f"- `{k}` [{rec.get('status')}] rev={rec.get('floor_revision', 1)} "
            f"budget={rec.get('budget_used_rounds', 0)}/{rec.get('budget_accept_rounds', 6)} "
            f"best={rec.get('best_speedup', 1.0)}x | tried: {tried}"
        )

    job_lines = [
        f"- `{j['job_id']}` ({j.get('kind')}, {j.get('status')}) target=`{j.get('target_key')}` "
        f"code=`{j.get('code_ref')}` result=`{j.get('result_path')}` poll=`{j.get('poll_cmd')}`"
        for j in pending_jobs[:6]
    ]
    ka_lines = [
        f"- `{j['job_id']}` host=`{j.get('host')}` handle=`{j.get('handle')}`"
        for j in active_keepalives[:4]
    ]
    dead_lines = [f"- {d}" for d in _read_recent_dead_ends(cfg, win, limit=6)]

    doc_lines = [
        f"# KSO Handover: `{win}` (gen {next_gen - 1} -> {next_gen})",
        f"- Generated: `{_now_iso()}` | Reason: `{reason}` | Stage: `{state.get('stage')}` | Cleared: `{locked_cnt}/{summ.get('total', len(matrix))}`",
        f"- Config: `{state.get('config_path')}` | Worktree: `{wt}` | HEAD: `{snap.get('head', 'UNKNOWN')[:12]}` | Dirty: `{snap.get('dirty')}`",
    ]
    if patch_info:
        doc_lines.append(f"- Dirty diff snapshot: `{patch_info['patch_path']}` (sha256 `{patch_info['sha256'][:12]}`)")
    doc_lines += [
        "",
        "## 1. Detached In-Flight GPU Jobs (DO NOT restart; poll & harvest first)",
        *(job_lines or ["- None."]),
    ]
    if ka_lines:
        doc_lines += ["", "## 2. Active Keepalive / GPU Reservations", *ka_lines]
    doc_lines += [
        "",
        "## 3. Remaining Targets (budget / floor_revision / tried hypotheses)",
        *(active_lines[:16] or ["- All targets cleared; verify missing S3 gates via `kso check-stop`."]),
        "",
        "## 4. Recent Dead-Ends (do not re-try)",
        *(dead_lines or ["- None recorded."]),
        "",
        "## 5. Mandatory Claim & Resume Sequence",
        f"1. `kso lease claim --config {state.get('config_path')} --window {win} --session {win}_g{next_gen} --handoff-token {token}`",
        f"2. `kso next --config {state.get('config_path')} --window {win} --session {win}_g{next_gen}`",
        "3. If Section 1 lists detached GPU jobs, poll their `result_path` / `poll_cmd` and mark completed via `kso handoff job complete` before dispatching new runs.",
        f"4. Never release GPUs until `kso check-stop --config {state.get('config_path')} --window {win}` returns EXIT=0.",
    ]
    handoff_md = "\n".join(doc_lines[:80]) + "\n"

    first_step = (
        f"Poll detached in-flight jobs ({', '.join(j['job_id'] for j in pending_jobs[:3])}) first; do not kill or duplicate them."
        if pending_jobs
        else "Resume active targets or missing S3 gates from `kso next`."
    )
    prompt_lines = [
        f"Take over KSO optimization window `{win}` (generation {next_gen}, cleared {locked_cnt}/{summ.get('total', len(matrix))}).",
        "",
        "Boot files (read ONLY these 3 items first):",
        f"1. `{handoff_doc_path}` (authoritative handover state, in-flight jobs, dead-ends)",
        f"2. `{state.get('config_path')}` (window contract & gates)",
        f"3. Run `kso next --config {state.get('config_path')} --window {win} --session {win}_g{next_gen}` after claiming the lease.",
        "",
        "Mandatory first commands:",
        f"- Claim fenced lease: `kso lease claim --config {state.get('config_path')} --window {win} --session {win}_g{next_gen} --handoff-token {token}`",
        f"- Next action: {first_step}",
        "- Hard rules: follow `kso-optimize` skill, keep forward 0-ULP / zero synthetic samples, and stop only after `kso check-stop` returns EXIT=0.",
    ]
    prompt_md = "\n".join(prompt_lines[:25]) + "\n"
    return handoff_md, prompt_md


def prepare_handoff(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    reason: str = "context_rotation",
    allow_dirty: bool = False,
    wip_commit: bool = False,
    force: bool = False,
    transcript_path: str | None = None,
) -> dict[str, Any]:
    """Atomically fence the active lease, snapshot state/diff, and emit <=80-line handoff artifacts."""
    sp = state_path_for_window(cfg, window_tag)
    scfg = get_session_config(cfg, window_tag)
    runs_dir = _runs_dir(cfg)

    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=False)

        if state.get("campaign_status") == "COMPLETED":
            raise KsoStateError("Window is already COMPLETED; handoff not needed", code="ALREADY_COMPLETED")

        rotations = len(state.get("session_history") or [])
        if not force and rotations >= int(scfg["max_rotations"]):
            raise KsoStateError(
                f"MAX_ROTATIONS_REACHED: {rotations}/{scfg['max_rotations']} (pass --force to override)",
                exit_code=EXIT_COOLDOWN_OR_CAP,
                code="MAX_ROTATIONS_REACHED",
            )

        wt = worktree_for_window(cfg, window_tag)
        ignores = _kso_ignore_paths(state)
        snap = git_snapshot(wt, ignore_paths=ignores)
        patch_info: dict[str, Any] | None = None
        lease = state["lease"]
        cur_gen = max(1, int(lease.get("generation", 1)))
        next_gen = cur_gen + 1

        if snap["is_git"] and snap["dirty"]:
            if wip_commit:
                subprocess.run(["git", "-C", str(wt), "add", "-A"], check=True, capture_output=True, text=True)
                subprocess.run(
                    ["git", "-C", str(wt), "commit", "-m", f"wip(kso-handoff): checkpoint {window_tag} g{cur_gen}"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                snap = git_snapshot(wt, ignore_paths=ignores)
            elif allow_dirty:
                patch_path = runs_dir / f"handoff_{window_tag}_g{next_gen}.patch"
                patch_info = _capture_dirty_patch(wt, patch_path)
            else:
                raise KsoStateError(
                    "WORKTREE_DIRTY: commit changes, pass --wip-commit, or pass --allow-dirty (captures diff patch for in-flight GPU runs)",
                    exit_code=EXIT_CONTRACT_OR_GATE,
                    code="WORKTREE_DIRTY",
                )

        token = secrets.token_hex(12)  # 96-bit secret
        tag = f"kso-handoff:{window_tag}-g{next_gen}"
        doc_path = runs_dir / f"handoff_{window_tag}_g{next_gen}.md"
        prompt_path = runs_dir / f"handoff_prompt_{window_tag}_g{next_gen}.md"
        handoff_md, prompt_md = _build_handoff_docs(cfg, state, next_gen, token, snap, patch_info, reason, doc_path)

        doc_path.write_text(handoff_md, encoding="utf-8")
        prompt_path.write_text(prompt_md, encoding="utf-8")
        keep = {doc_path.name, prompt_path.name}
        if patch_info:
            keep.add(Path(patch_info["patch_path"]).name)
        archived = _archive_old_handoffs(runs_dir, window_tag, keep)

        now = _now_ts()
        lease["handoff_pending"] = True
        lease["fenced"] = True
        lease["handoff_token"] = token
        lease["handoff_reason"] = reason
        lease["handoff_at"] = _now_iso()
        lease["handoff_expires_at"] = now + int(scfg["handoff_ttl_sec"])
        lease["handoff_tag"] = tag
        lease["handoff_doc"] = str(doc_path)
        lease["handoff_prompt"] = str(prompt_path)
        lease["generation"] = cur_gen
        state["lease"] = lease
        state.setdefault("audit_log", []).append(
            {"at": _now_iso(), "event": "handoff_prepare", "session_id": session_id, "generation": cur_gen, "next_generation": next_gen, "tag": tag}
        )
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)

        return {
            "window_tag": window_tag,
            "generation": cur_gen,
            "next_generation": next_gen,
            "fenced": True,
            "handoff_token": token,
            "handoff_tag": tag,
            "handoff_doc": str(doc_path),
            "handoff_prompt": str(prompt_path),
            "dirty_patch": patch_info,
            "archived": archived,
            "claim_cmd": f"kso lease claim --config {state.get('config_path')} --window {window_tag} --session {window_tag}_g{next_gen} --handoff-token {token}",
        }


def rollback_handoff(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    reason: str = "manual_rollback",
) -> dict[str, Any]:
    """Explicitly un-fence a prepared handoff (only callable by the fenced holder session)."""
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        lease = state.get("lease") or {}
        if not lease.get("fenced") and not lease.get("handoff_pending"):
            return {"window_tag": window_tag, "rolled_back": False, "detail": "Window is not fenced"}
        if lease.get("session_id") != session_id:
            raise KsoStateError(
                f"LEASE_HELD_BY_OTHER: only fenced holder '{lease.get('session_id')}' may rollback",
                exit_code=EXIT_LEASE_CONFLICT,
                code="LEASE_HELD_BY_OTHER",
            )
        lease["fenced"] = False
        lease["handoff_pending"] = False
        lease["handoff_token"] = None
        lease["handoff_expires_at"] = None
        lease["successor_id"] = None
        state["lease"] = lease
        state.setdefault("audit_log", []).append(
            {"at": _now_iso(), "event": "handoff_rollback", "session_id": session_id, "reason": reason}
        )
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return {"window_tag": window_tag, "rolled_back": True, "reason": reason, "lease": lease}


def _probe_antigravity_by_tag(addr: str, csrf: str, tag: str) -> str | None:
    req = urllib.request.Request(
        f"http://{addr}/product.v1.ConversationService/ListConversations",
        data=json.dumps({"pageSize": 20, "tags": [tag], "includeArchived": False}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Connect-Protocol-Version": "1", "x-antigravity-csrf-token": csrf},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            convs = data.get("conversations") or []
            if convs:
                return str(convs[0].get("conversationId") or convs[0].get("id") or "")
    except Exception:
        return None
    return None


def _record_successor(cfg: dict[str, Any], window_tag: str, successor_id: str) -> None:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        lease = state.get("lease") or {}
        lease["successor_id"] = successor_id
        state["lease"] = lease
        state.setdefault("audit_log", []).append(
            {"at": _now_iso(), "event": "handoff_spawned", "successor_id": successor_id}
        )
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)

    scfg = get_session_config(cfg, window_tag)
    idx_path = resolve_cfg_path(cfg, scfg.get("sessions_index_file"))
    if idx_path and idx_path.is_file():
        try:
            doc = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(doc.get("windows"), dict) and window_tag in doc["windows"]:
                old_cid = doc["windows"][window_tag].get("conversation_id")
                doc["windows"][window_tag]["prev_conversation_id"] = old_cid
                doc["windows"][window_tag]["conversation_id"] = successor_id
                _atomic_write(idx_path, doc)
        except Exception:
            pass


def execute_handoff(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    reason: str = "context_rotation",
    allow_dirty: bool = False,
    wip_commit: bool = False,
    force: bool = False,
    spawn: bool | None = None,
    runtime_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Prepare a fenced handoff and optionally spawn the successor session safely."""
    scfg = get_session_config(cfg, window_tag)
    do_spawn = bool(scfg.get("auto_spawn", False)) if spawn is None else bool(spawn)
    runtime = _detect_runtime(runtime_override or scfg.get("runtime", "auto"), None)

    prep = prepare_handoff(
        cfg=cfg,
        window_tag=window_tag,
        session_id=session_id,
        reason=reason,
        allow_dirty=allow_dirty,
        wip_commit=wip_commit,
        force=force,
    )

    if not do_spawn or runtime == "manual":
        prep["spawn_status"] = "MANUAL"
        return prep

    prompt_path = Path(prep["handoff_prompt"])
    prompt_text = prompt_path.read_text(encoding="utf-8")
    tag = prep["handoff_tag"]
    next_gen = prep["next_generation"]

    if runtime == "antigravity":
        addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        model = model_override or scfg.get("model")
        if not addr or not csrf:
            rollback_handoff(cfg, window_tag, session_id, reason="missing_antigravity_env")
            raise KsoStateError(
                "ANTIGRAVITY_ENV_MISSING: ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN not set; lease rolled back",
                exit_code=EXIT_CONTRACT_OR_GATE,
                code="ANTIGRAVITY_ENV_MISSING",
            )
        if not model:
            rollback_handoff(cfg, window_tag, session_id, reason="missing_explicit_model")
            raise KsoStateError(
                "MODEL_REQUIRED: Antigravity CreateConversation defaults to 'flash'; set session.model or --model explicitly",
                exit_code=EXIT_CONTRACT_OR_GATE,
                code="MODEL_REQUIRED",
            )
        body: dict[str, Any] = {
            "title": f"{window_tag}-g{next_gen}",
            "model": str(model),
            "tags": ["kso-handoff", tag],
            "prompt": [{"text": prompt_text}],
        }
        proj_id = os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()
        if proj_id:
            body["projectId"] = proj_id
            if scfg.get("environment_id"):
                body["environmentId"] = str(scfg["environment_id"])

        req = urllib.request.Request(
            f"http://{addr}/product.v1.ConversationService/CreateConversation",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Connect-Protocol-Version": "1", "x-antigravity-csrf-token": csrf},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            conv = data.get("conversation") or {}
            cid = str(conv.get("conversationId") or conv.get("id") or "")
            if cid:
                _record_successor(cfg, window_tag, cid)
            prep["spawn_status"] = "SPAWNED"
            prep["successor_id"] = cid
            return prep
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                rollback_handoff(cfg, window_tag, session_id, reason=f"http_{exc.code}")
                raise KsoStateError(f"SPAWN_REJECTED_HTTP_{exc.code}: lease rolled back", code="SPAWN_REJECTED") from exc
            existing = _probe_antigravity_by_tag(addr, csrf, tag)
            if existing:
                _record_successor(cfg, window_tag, existing)
                prep["spawn_status"] = "SPAWNED_VERIFIED_BY_TAG"
                prep["successor_id"] = existing
                return prep
            prep["spawn_status"] = "SPAWN_UNCERTAIN_FENCED"
            prep["spawn_error"] = f"HTTP {exc.code}; lease kept fenced to prevent split-brain"
            return prep
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ConnectionRefusedError):
                rollback_handoff(cfg, window_tag, session_id, reason="connection_refused")
                raise KsoStateError("SPAWN_CONNECTION_REFUSED: lease rolled back", code="SPAWN_REFUSED") from exc
            existing = _probe_antigravity_by_tag(addr, csrf, tag)
            if existing:
                _record_successor(cfg, window_tag, existing)
                prep["spawn_status"] = "SPAWNED_VERIFIED_BY_TAG"
                prep["successor_id"] = existing
                return prep
            prep["spawn_status"] = "SPAWN_UNCERTAIN_FENCED"
            prep["spawn_error"] = f"{exc}; lease kept fenced to prevent split-brain"
            return prep

    if runtime in ("cmd", "claude"):
        tmpl = str(scfg.get("spawn_cmd") or "").strip()
        if not tmpl:
            rollback_handoff(cfg, window_tag, session_id, reason="missing_spawn_cmd")
            raise KsoStateError(
                "SPAWN_CMD_MISSING: set session.spawn_cmd with {prompt_file} placeholder (or use runtime: manual)",
                code="SPAWN_CMD_MISSING",
            )
        argv = [arg.replace("{prompt_file}", str(prompt_path)) for arg in shlex.split(tmpl)]
        log_path = _runs_dir(cfg) / f"handoff_spawn_{window_tag}_g{next_gen}.log"
        try:
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            rollback_handoff(cfg, window_tag, session_id, reason="spawn_oserror")
            raise KsoStateError(f"SPAWN_FAILED: {exc}; lease rolled back", code="SPAWN_FAILED") from exc
        _record_successor(cfg, window_tag, f"pid:{proc.pid}")
        prep["spawn_status"] = "SPAWNED_DETACHED"
        prep["successor_pid"] = proc.pid
        prep["spawn_log"] = str(log_path)
        return prep

    prep["spawn_status"] = "MANUAL"
    return prep

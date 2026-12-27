"""Schema v3 atomic `(target, gpu)` state machine with partitioned contract locking.

Key invariants (post Round 1 & Round 2 adversarial audit):
- F1/R2-S1: Reads `kso.yaml` directly; locks immutable contract subset (`contract_sha256`),
            warns-only on ops drift (`ops_sha256`).
- F2: `sync_round` never flips `QUEUED`/`R0_PENDING` to `ACTIVE`; persists `input_path` + trajectory.
- F3: Enforces non-empty matching `--session` on every mutating call when lease active (`EXIT=4`);
      enforces `_check_contract_integrity` on every command; `approve_escalation` verifies `BUDGET_ESCALATE`.
- B1/B3: Separates `s2_cleared` from `allow_gpu_release`; `check_stop` requires BOTH `s2_cleared`
         AND all `required_s3_gates` passed at the live clean `git_head`.
- R2-2: Per-item `floor_revision` bump archives previous `hypotheses_tried`.
- R2-3: Explicit `reopen` + `Path.parts` `reopen_affected`; any reopen or S2 change rolls
        `S3/S4/COMPLETED` back to `S2_SEARCH_LOOP` + `ACTIVE` and invalidates old S3 gates.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kernel_sol_opt.audit import path_matches_rule
from kernel_sol_opt.config import (
    compute_contract_sha256,
    compute_ops_sha256,
    get_window,
    load_kso_config,
    required_s3_gates,
    resolve_cfg_path,
)
from kernel_sol_opt.gate import sha256_file
from kernel_sol_opt.report import CLEARED_STATUSES

EXIT_OK = 0
EXIT_CONTRACT_OR_GATE = 2
EXIT_LEASE_CONFLICT = 4


class KsoStateError(RuntimeError):
    def __init__(self, message: str, exit_code: int = EXIT_CONTRACT_OR_GATE, code: str = "STATE_ERROR"):
        super().__init__(message)
        self.exit_code = exit_code
        self.code = code


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_ts() -> float:
    return time.time()


def git_snapshot(worktree: Path | None, ignore_paths: list[Path] | None = None) -> dict[str, Any]:
    if not worktree or not (worktree / ".git").exists():
        return {"is_git": False, "head": "NO_GIT", "dirty": False}
    r_head = subprocess.run(["git", "-C", str(worktree), "rev-parse", "HEAD"], capture_output=True, text=True)
    r_st = subprocess.run(["git", "-C", str(worktree), "status", "--porcelain"], capture_output=True, text=True)
    ignores = [p.resolve() for p in (ignore_paths or []) if p is not None]
    dirty = False
    if r_st.returncode == 0:
        for line in r_st.stdout.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip().split(" -> ")[-1].strip()
            fp = (worktree / rel).resolve()
            if any(fp == ig or fp.is_relative_to(ig) for ig in ignores):
                continue
            dirty = True
            break
    return {
        "is_git": True,
        "head": r_head.stdout.strip() if r_head.returncode == 0 else "UNKNOWN",
        "dirty": dirty,
    }


def _atomic_write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kso_state_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        raise KsoStateError(f"State file not found: {state_path}", exit_code=EXIT_CONTRACT_OR_GATE, code="STATE_MISSING")
    return json.loads(state_path.read_text(encoding="utf-8"))


def state_path_for_window(cfg: dict[str, Any], window_tag: str) -> Path:
    w = get_window(cfg, window_tag)
    sp = resolve_cfg_path(cfg, w.get("state_file") or f"./kso_runs/state_{window_tag}.json")
    assert sp is not None
    return sp


def worktree_for_window(cfg: dict[str, Any], window_tag: str) -> Path:
    w = get_window(cfg, window_tag)
    wt = resolve_cfg_path(cfg, w.get("worktree"))
    if wt and wt.exists():
        return wt
    return Path(cfg.get("_base_dir", ".")).resolve()


def _check_contract_integrity(state: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Verify immutable contract hash (hard error EXIT=2) and audit ops hash (warn-only) [R2-S1, F3]."""
    tag = str(state["window_tag"])
    live_contract = compute_contract_sha256(cfg, tag)
    if live_contract != state.get("contract_sha256"):
        raise KsoStateError(
            f"CONTRACT_TAMPERED: window '{tag}' immutable contract changed "
            f"(expected {str(state.get('contract_sha256'))[:12]}, got {live_contract[:12]})",
            exit_code=EXIT_CONTRACT_OR_GATE,
            code="CONTRACT_TAMPERED",
        )
    warnings: list[str] = []
    live_ops = compute_ops_sha256(cfg, tag)
    if live_ops != state.get("ops_sha256"):
        warnings.append(f"ops_sha256 changed ({str(state.get('ops_sha256'))[:12]} -> {live_ops[:12]})")
        state["ops_sha256"] = live_ops
        state.setdefault("audit_log", []).append({"at": _now_iso(), "event": "ops_drift", "detail": warnings[-1]})
    return warnings


def _require_lease(state: dict[str, Any], session_id: str | None, auto_renew: bool = True, ttl_sec: int = 3600) -> None:
    """Enforce single-writer token lease on all mutations (empty --session rejected when active [F3])."""
    lease = state.get("lease") or {}
    holder = lease.get("session_id")
    expires_at = float(lease.get("expires_at", 0.0))
    now = _now_ts()
    active = bool(holder and expires_at > now)

    if active:
        if not session_id or session_id != holder:
            raise KsoStateError(
                f"LEASE_HELD_BY_OTHER: active lease held by '{holder}' (caller session='{session_id or ''}')",
                exit_code=EXIT_LEASE_CONFLICT,
                code="LEASE_HELD_BY_OTHER",
            )
        if auto_renew:
            lease["expires_at"] = now + ttl_sec
            lease["renewed_at"] = _now_iso()
            state["lease"] = lease
    else:
        if not session_id:
            raise KsoStateError(
                "SESSION_REQUIRED: mutating commands require --session <id>",
                exit_code=EXIT_LEASE_CONFLICT,
                code="SESSION_REQUIRED",
            )
        state["lease"] = {
            "session_id": session_id,
            "acquired_at": _now_iso(),
            "renewed_at": _now_iso(),
            "expires_at": now + ttl_sec,
            "handoff_pending": False,
        }


def _kso_ignore_paths(state: dict[str, Any]) -> list[Path]:
    out: list[Path] = []
    if state.get("config_path"):
        out.append(Path(str(state["config_path"])))
    if state.get("state_dir"):
        out.append(Path(str(state["state_dir"])))
    return out


def missing_s3_gates(state: dict[str, Any], worktree: Path | None) -> list[dict[str, str]]:
    """Return required S3 gates that are missing, failed, or stale vs live clean git HEAD [B1, B3]."""
    req = list(state.get("required_s3_gates", []))
    if not req:
        return [{"level": "CONFIG", "reason": "required_s3_gates is empty"}]
    snap = git_snapshot(worktree, ignore_paths=_kso_ignore_paths(state))
    gates = state.get("verification_gates", {})
    missing: list[dict[str, str]] = []
    for lvl in req:
        rec = gates.get(lvl)
        if not isinstance(rec, dict) or rec.get("status") != "passed":
            missing.append({"level": lvl, "reason": "not passed"})
            continue
        if snap["is_git"]:
            if snap["dirty"]:
                missing.append({"level": lvl, "reason": "worktree has uncommitted changes"})
                continue
            if rec.get("git_head") != snap["head"]:
                missing.append({"level": lvl, "reason": f"stale git_head ({str(rec.get('git_head'))[:8]} != {snap['head'][:8]})"})
                continue
    return missing


def recompute_summary(state: dict[str, Any], worktree: Path | None) -> None:
    """Derive s2_cleared, s3_passed, allow_gpu_release, and stage monotonically from truth [B1, B3, R2-3]."""
    matrix = state.get("target_matrix", {})
    total = len(matrix)
    cleared = sum(1 for r in matrix.values() if r["status"] in ("LOCKED", "BLOCKED_EXTERNAL"))
    s2_cleared = (total > 0 and cleared == total)
    miss = missing_s3_gates(state, worktree)
    s3_passed = (len(miss) == 0)

    state["summary"] = {
        "total": total,
        "cleared": cleared,
        "s2_cleared": s2_cleared,
        "s3_passed": s3_passed,
        "missing_s3_gates": miss,
    }

    if state.get("aborted_by_human"):
        state["allow_gpu_release"] = True
        state["campaign_status"] = "ABORTED_BY_HUMAN"
        return

    if not s2_cleared:
        # Roll back S3/S4/COMPLETED whenever any target reopens [R2-3]
        state["allow_gpu_release"] = False
        if state.get("stage") in ("S3_FINAL_GATE", "S4_RELEASE", "COMPLETED"):
            state["stage"] = "S2_SEARCH_LOOP"
        state["campaign_status"] = "ACTIVE"
        return

    if s2_cleared and not s3_passed:
        state["allow_gpu_release"] = False
        state["stage"] = "S3_FINAL_GATE"
        state["campaign_status"] = "WAITING_S3_GATES"
        return

    state["allow_gpu_release"] = True
    state["stage"] = "COMPLETED"
    state["campaign_status"] = "COMPLETED"


def init_window_state(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    max_active: int = 2,
    ttl_sec: int = 3600,
    force: bool = False,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    if sp.is_file() and not force:
        raise KsoStateError(f"State already exists at {sp}; use `kso next` or pass --force", code="ALREADY_INITIALIZED")
    w = get_window(cfg, window_tag)
    wt = worktree_for_window(cfg, window_tag)
    req_gates = required_s3_gates(cfg, window_tag)

    matrix: dict[str, dict[str, Any]] = {}
    active_count = 0
    for t in w["targets"]:
        tid = str(t["id"])
        gpus = [str(g).lower() for g in (t.get("gpus") or w.get("gpus") or [])]
        needs_r0 = bool(t.get("needs_r0_bringup", False))
        for g in gpus:
            key = f"{tid}::{g}"
            if needs_r0:
                init_status = "R0_PENDING"
            elif active_count < max_active:
                init_status = "ACTIVE"
                active_count += 1
            else:
                init_status = "QUEUED"
            matrix[key] = {
                "target_id": tid,
                "name": str(t.get("name") or tid),
                "gpu": g,
                "category": str(t.get("category", "single_2d")),
                "priority": str(t.get("priority", "P1")).upper(),
                "status": init_status,
                "judge_status": None,
                "floor_revision": 1,
                "budget_accept_rounds": int(t.get("budget_accept_rounds", 6)),
                "budget_used_rounds": 0,
                "hypotheses_tried": [],
                "archived_hypotheses": [],
                "best_speedup": 1.0,
                "best_sol_practical_pct": None,
                "best_sol_theo_pct": None,
                "best_ratio": None,
                "depends_files": list(t.get("depends_files", [])),
                "trajectory": [],
            }

    now = _now_ts()
    state: dict[str, Any] = {
        "schema_version": 3,
        "project": cfg["project"]["name"],
        "window_tag": window_tag,
        "config_path": cfg["_config_path"],
        "state_dir": str(resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./kso_runs"))),
        "worktree": str(wt),
        "contract_sha256": compute_contract_sha256(cfg, window_tag),
        "ops_sha256": compute_ops_sha256(cfg, window_tag),
        "required_s3_gates": req_gates,
        "stage": "S0_INTAKE",
        "campaign_status": "ACTIVE",
        "allow_gpu_release": False,
        "aborted_by_human": False,
        "lease": {
            "session_id": session_id,
            "acquired_at": _now_iso(),
            "renewed_at": _now_iso(),
            "expires_at": now + ttl_sec,
            "handoff_pending": False,
        },
        "target_matrix": matrix,
        "round_ledger": [],
        "verification_gates": {},
        "audit_log": [{"at": _now_iso(), "event": "init", "session_id": session_id}],
        "updated_at": _now_iso(),
    }
    recompute_summary(state, wt)
    _atomic_write(sp, state)
    return state


def select_next(cfg: dict[str, Any], window_tag: str, session_id: str | None = None, max_active: int = 2) -> dict[str, Any]:
    """Combined resume + status + active-target promotion (`kso next`)."""
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp)
    warnings = _check_contract_integrity(state, cfg)
    wt = worktree_for_window(cfg, window_tag)
    if session_id:
        _require_lease(state, session_id, auto_renew=True)

    matrix = state["target_matrix"]
    # Promote REOPEN / QUEUED up to max_active when caller owns the lease
    active_keys = [k for k, r in matrix.items() if r["status"] in ("ACTIVE", "REOPEN")]
    if session_id and len(active_keys) < max_active:
        prio_rank = {"P0": 0, "P1": 1, "P2": 2}
        queued = sorted(
            (k for k, r in matrix.items() if r["status"] == "QUEUED"),
            key=lambda k: (prio_rank.get(matrix[k]["priority"], 9), k),
        )
        for k in queued[: max_active - len(active_keys)]:
            matrix[k]["status"] = "ACTIVE"
            active_keys.append(k)

    recompute_summary(state, wt)
    state["updated_at"] = _now_iso()
    if session_id:
        _atomic_write(sp, state)

    r0_pending = [k for k, r in matrix.items() if r["status"] == "R0_PENDING"]
    if state["allow_gpu_release"]:
        next_action = "All targets cleared and S3 gates verified; run `kso check-stop` and release GPUs."
    elif state["summary"]["s2_cleared"]:
        miss_lvls = [m["level"] for m in state["summary"]["missing_s3_gates"]]
        next_action = f"S2 cleared; run `kso gate --level <L>` for missing S3 gates: {miss_lvls}"
    elif r0_pending and not active_keys:
        next_action = f"Complete R0 correctness bring-up for {r0_pending}, then `kso override r0-ready`."
    else:
        next_action = f"Profile & optimize active targets {active_keys}, then run `kso round`."

    return {
        "window_tag": window_tag,
        "stage": state["stage"],
        "campaign_status": state["campaign_status"],
        "allow_gpu_release": state["allow_gpu_release"],
        "summary": state["summary"],
        "active_targets": active_keys,
        "r0_pending": r0_pending,
        "next_action": next_action,
        "warnings": warnings,
    }


def sync_round_to_state(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Ingest judge_round output atomically into state (never flips QUEUED/R0_PENDING [F2, F3, R2-2])."""
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    _require_lease(state, session_id, auto_renew=True)
    wt = worktree_for_window(cfg, window_tag)

    gpu_key = str(summary["gpu"]).lower()
    round_idx = int(summary["round"])
    matrix = state["target_matrix"]

    # Record round ledger with deduplication on (gpu, round, input_path) [F2]
    ledger_entry = {
        "gpu": gpu_key,
        "round": round_idx,
        "verdict": summary["verdict"],
        "input_path": summary["input_path"],
        "summary_path": summary.get("summary_path"),
        "at": _now_iso(),
    }
    ledger = state.setdefault("round_ledger", [])
    replaced = False
    for i, old in enumerate(ledger):
        if old.get("gpu") == gpu_key and int(old.get("round", -1)) == round_idx and old.get("input_path") == ledger_entry["input_path"]:
            ledger[i] = ledger_entry
            replaced = True
            break
    if not replaced:
        ledger.append(ledger_entry)

    # Invalidate prior S3 gates whenever new S2 round measurements arrive [B3]
    state["verification_gates"] = {}
    state["stage"] = "S2_SEARCH_LOOP"

    for it in summary.get("items", []):
        if it.get("inherited"):
            continue
        tid = str(it["id"])
        key = f"{tid}::{gpu_key}"
        if key not in matrix:
            continue
        rec = matrix[key]
        # Never mutate untouched QUEUED or R0_PENDING (only submitted items appear here)
        jstat = str(it["status"])
        rec["judge_status"] = jstat
        rec["trajectory"] = it.get("trajectory", rec.get("trajectory", []))

        hyp = it.get("hypothesis_id")
        if hyp and hyp not in rec["hypotheses_tried"]:
            rec["hypotheses_tried"].append(str(hyp))

        if it.get("route_accepted"):
            rec["budget_used_rounds"] = int(rec.get("budget_used_rounds", 0)) + 1

        sp_val = float(it.get("speedup", 1.0))
        basis_sig = it.get("metric_basis_sig")
        prev_sig = rec.get("metric_basis_sig")
        basis_changed = bool(basis_sig and prev_sig and basis_sig != prev_sig)
        if basis_sig:
            rec["metric_basis_sig"] = basis_sig

        # Always persist authoritative latest round measurements to prevent cross-basis staleness
        rec["latest_speedup"] = sp_val
        rec["latest_lat_base_us"] = it.get("lat_base_us")
        rec["latest_lat_cur_us"] = it.get("lat_cur_us")
        rec["latest_ai"] = it.get("ai")
        rec["latest_tf"] = it.get("tf")
        if it.get("sol_practical_pct") is not None:
            rec["latest_sol_practical_pct"] = it["sol_practical_pct"]
        if it.get("sol_theo_pct") is not None:
            rec["latest_sol_theo_pct"] = it["sol_theo_pct"]
        if it.get("ratio_vs_practical_overlap") is not None:
            rec["latest_ratio"] = it["ratio_vs_practical_overlap"]

        if jstat != "REGRESSION" and (basis_changed or sp_val >= float(rec.get("best_speedup", 1.0))):
            rec["best_speedup"] = sp_val
            if it.get("sol_practical_pct") is not None:
                rec["best_sol_practical_pct"] = it["sol_practical_pct"]
            if it.get("sol_theo_pct") is not None:
                rec["best_sol_theo_pct"] = it["sol_theo_pct"]
            if it.get("ratio_vs_practical_overlap") is not None:
                rec["best_ratio"] = it["ratio_vs_practical_overlap"]

        if jstat == "FLOOR_INVALIDATED":
            # Per-item floor bump + isolate old hypotheses [R2-2]
            rec["archived_hypotheses"].append({"floor_revision": rec["floor_revision"], "hypotheses": list(rec["hypotheses_tried"])})
            rec["hypotheses_tried"] = []
            rec["floor_revision"] = int(rec.get("floor_revision", 1)) + 1
            rec["status"] = "ACTIVE"
        elif jstat == "DONE_WALL":
            # Guard against bypassing >=2 distinct hypotheses [F3]
            if len(it.get("distinct_hypotheses") or []) < 2:
                rec["status"] = "ACTIVE"
            else:
                rec["status"] = "LOCKED"
        elif jstat in ("DONE_SOL", "DONE_BUDGET"):
            rec["status"] = "LOCKED"
        elif jstat == "BLOCKED_EXTERNAL":
            rec["status"] = "BLOCKED_EXTERNAL"
            rec["blocker_evidence"] = it.get("blocker_evidence")
        else:
            rec["status"] = "ACTIVE"

    state.setdefault("audit_log", []).append(
        {"at": _now_iso(), "event": "round_sync", "gpu": gpu_key, "round": round_idx, "verdict": summary["verdict"]}
    )
    recompute_summary(state, wt)
    state["updated_at"] = _now_iso()
    _atomic_write(sp, state)
    return state


def record_gate_result(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    level: str,
    passed: bool,
    exit_code: int,
    cmd: str,
    manifest_sha: str | None = None,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    _require_lease(state, session_id, auto_renew=True)
    wt = worktree_for_window(cfg, window_tag)
    snap = git_snapshot(wt, ignore_paths=_kso_ignore_paths(state))

    state.setdefault("verification_gates", {})[level] = {
        "status": "passed" if passed else "failed",
        "exit_code": int(exit_code),
        "cmd": cmd,
        "git_head": snap["head"],
        "dirty": snap["dirty"],
        "manifest_sha256": manifest_sha,
        "at": _now_iso(),
    }
    state.setdefault("audit_log", []).append({"at": _now_iso(), "event": "gate", "level": level, "passed": passed, "head": snap["head"][:8]})
    recompute_summary(state, wt)
    state["updated_at"] = _now_iso()
    _atomic_write(sp, state)
    return state


def lease_action(
    cfg: dict[str, Any],
    window_tag: str,
    action: str,
    session_id: str,
    ttl_sec: int = 3600,
    reason: str = "",
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    now = _now_ts()
    lease = state.get("lease") or {}
    holder = lease.get("session_id")
    active = bool(holder and float(lease.get("expires_at", 0.0)) > now)

    if action in ("acquire", "claim"):
        if active and holder != session_id and not lease.get("handoff_pending"):
            raise KsoStateError(f"LEASE_HELD_BY_OTHER: '{holder}' holds active lease", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_HELD_BY_OTHER")
        state["lease"] = {
            "session_id": session_id,
            "acquired_at": _now_iso(),
            "renewed_at": _now_iso(),
            "expires_at": now + ttl_sec,
            "handoff_pending": False,
        }
    elif action == "renew":
        _require_lease(state, session_id, auto_renew=True, ttl_sec=ttl_sec)
    elif action == "handoff":
        _require_lease(state, session_id, auto_renew=False)
        lease["handoff_pending"] = True
        lease["handoff_reason"] = reason or "context_rotation"
        lease["handoff_at"] = _now_iso()
        state["lease"] = lease
    elif action == "release":
        _require_lease(state, session_id, auto_renew=False)
        state["lease"] = {"session_id": None, "expires_at": 0.0, "handoff_pending": False, "released_at": _now_iso()}
    else:
        raise KsoStateError(f"Unknown lease action: {action}")

    state.setdefault("audit_log", []).append({"at": _now_iso(), "event": f"lease_{action}", "session_id": session_id})
    state["updated_at"] = _now_iso()
    _atomic_write(sp, state)
    return state["lease"]


def override_action(
    cfg: dict[str, Any],
    window_tag: str,
    action: str,
    session_id: str,
    target_id: str | None = None,
    gpu: str | None = None,
    reason: str = "",
    confirm_file: str | None = None,
    changed_files: list[str] | None = None,
    apply: bool = False,
    extend_budget: int = 0,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    _require_lease(state, session_id, auto_renew=True)
    wt = worktree_for_window(cfg, window_tag)
    matrix = state["target_matrix"]

    def _matching_keys() -> list[str]:
        keys = []
        for k, r in matrix.items():
            if target_id and r["target_id"] != target_id:
                continue
            if gpu and r["gpu"] != gpu.lower():
                continue
            keys.append(k)
        return keys

    if action == "r0-ready":
        keys = [k for k in _matching_keys() if matrix[k]["status"] == "R0_PENDING"]
        if not keys:
            raise KsoStateError("No matching R0_PENDING target found")
        for k in keys:
            matrix[k]["status"] = "ACTIVE"
        state["verification_gates"] = {}
        detail = {"promoted_from_r0": keys}

    elif action == "reopen":
        if not target_id or len(reason.strip()) < 8:
            raise KsoStateError("override reopen requires --target and --reason (>=8 chars)")
        keys = _matching_keys()
        if not keys:
            raise KsoStateError(f"Target '{target_id}' not found in window '{window_tag}'")
        for k in keys:
            matrix[k]["status"] = "REOPEN"
            matrix[k]["reopen_reason"] = reason.strip()
        state["verification_gates"] = {}
        detail = {"reopened": keys}

    elif action == "reopen-affected":
        files = changed_files or []
        if not files:
            raise KsoStateError("override reopen-affected requires --changed-files")
        affected = []
        for k, r in matrix.items():
            if r["status"] != "LOCKED":
                continue
            deps = r.get("depends_files", [])
            if any(path_matches_rule(cf, df) for cf in files for df in deps):
                affected.append(k)
        if apply and affected:
            for k in affected:
                matrix[k]["status"] = "REOPEN"
                matrix[k]["reopen_reason"] = f"depends_files touched: {files}"
            state["verification_gates"] = {}
        detail = {"affected": affected, "applied": bool(apply and affected)}

    elif action == "block":
        if not target_id or len(reason.strip()) < 16:
            raise KsoStateError("override block requires --target and verifiable --reason (>=16 chars)")
        keys = _matching_keys()
        if not keys:
            raise KsoStateError(f"Target '{target_id}' not found")
        for k in keys:
            matrix[k]["status"] = "BLOCKED_EXTERNAL"
            matrix[k]["blocker_evidence"] = reason.strip()
        detail = {"blocked": keys}

    elif action == "escalate":
        if not target_id or not confirm_file:
            raise KsoStateError("override escalate requires --target and --confirm-file")
        cp = Path(confirm_file)
        if not cp.is_file() or len(cp.read_text(encoding="utf-8").strip()) < 16:
            raise KsoStateError(f"Invalid human confirmation file: {cp}")
        csha = sha256_file(cp)
        keys = _matching_keys()
        if not keys:
            raise KsoStateError(f"Target '{target_id}' not found")
        for k in keys:
            if matrix[k].get("judge_status") != "BUDGET_ESCALATE":
                raise KsoStateError(f"Target '{k}' is not in BUDGET_ESCALATE (current={matrix[k].get('judge_status')})")
            if extend_budget > 0:
                matrix[k]["budget_accept_rounds"] = int(matrix[k]["budget_accept_rounds"]) + int(extend_budget)
                matrix[k]["status"] = "ACTIVE"
            else:
                matrix[k]["status"] = "LOCKED"
                matrix[k]["judge_status"] = "DONE_BUDGET"
            matrix[k]["escalation_confirm_sha256"] = csha
        detail = {"escalated": keys, "confirm_sha256": csha, "extend_budget": extend_budget}

    elif action == "abort":
        if not confirm_file:
            raise KsoStateError("override abort requires --confirm-file")
        cp = Path(confirm_file)
        if not cp.is_file() or len(cp.read_text(encoding="utf-8").strip()) < 16:
            raise KsoStateError(f"Invalid human abort confirmation file: {cp}")
        state["aborted_by_human"] = True
        state["abort_confirm_sha256"] = sha256_file(cp)
        detail = {"aborted": True, "confirm_sha256": state["abort_confirm_sha256"]}

    else:
        raise KsoStateError(f"Unknown override action: {action}")

    state.setdefault("audit_log", []).append({"at": _now_iso(), "event": f"override_{action}", "detail": detail})
    recompute_summary(state, wt)
    state["updated_at"] = _now_iso()
    _atomic_write(sp, state)
    return {"window_tag": window_tag, "action": action, "detail": detail, "summary": state["summary"], "allow_gpu_release": state["allow_gpu_release"]}


def check_stop(cfg: dict[str, Any], window_tag: str) -> dict[str, Any]:
    """Fail-closed GPU release check: returns exit_code=0 ONLY when S2 cleared AND S3 gates valid [B1, B3]."""
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    wt = worktree_for_window(cfg, window_tag)
    recompute_summary(state, wt)
    _atomic_write(sp, state)
    allowed = bool(state["allow_gpu_release"])
    return {
        "exit_code": EXIT_OK if allowed else EXIT_CONTRACT_OR_GATE,
        "allow_gpu_release": allowed,
        "stage": state["stage"],
        "campaign_status": state["campaign_status"],
        "summary": state["summary"],
    }

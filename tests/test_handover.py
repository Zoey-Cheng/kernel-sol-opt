"""Tests for v0.4.0 context-health monitoring, detached GPU job tracking, fenced handoff, and hooks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path
from unittest import mock

import pytest
import yaml

from kernel_sol_opt.cli import main as cli_main
from kernel_sol_opt.config import compute_contract_sha256, compute_ops_sha256, load_kso_config
from kernel_sol_opt.handover import (
    EXIT_COOLDOWN_OR_CAP,
    EXIT_MUST_ROTATE,
    EXIT_WARN_ROTATE,
    execute_handoff,
    inspect_session_health,
    manage_inflight_job,
    parse_transcript_incremental,
    prepare_handoff,
    rollback_handoff,
)
from kernel_sol_opt.installer import install_skills
from kernel_sol_opt.state import (
    EXIT_LEASE_CONFLICT,
    KsoStateError,
    init_window_state,
    lease_action,
    load_state,
    select_next,
    state_path_for_window,
)


def _make_git_workspace(tmp_path: Path, session_extra: dict | None = None) -> tuple[Path, Path]:
    wt = tmp_path / "wt"
    wt.mkdir()
    subprocess.run(["git", "-C", str(wt), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(wt), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(wt), "config", "user.name", "Test"], check=True)
    (wt / "kernel.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(wt), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(wt), "commit", "-q", "-m", "init"], check=True)

    cfg_doc = {
        "schema_version": 3,
        "project": {"name": "demo-kernels", "source_paths": ["."]},
        "paths": {"runs_dir": "./kso_runs", "dead_ends_file": "./kso_runs/dead_ends.jsonl"},
        "session": {"max_compactions": 3, "warn_ctx_tokens": 200000, "hard_ctx_tokens": 300000, "max_steps": 500, "min_steps_before_rotate": 2, "min_cooldown_sec": 0, **(session_extra or {})},
        "windows": [
            {
                "tag": "w1",
                "worktree": str(wt),
                "state_file": "./kso_runs/state_w1.json",
                "gpus": ["h100_sxm"],
                "targets": [{"id": "op1", "name": "Op1", "category": "single_2d", "track": "forward_0ulp", "gpus": ["h100_sxm"]}],
            }
        ],
        "gates": {"L0_STATIC": {"gpus": 0, "required_for_s3": True, "cmd": "true"}},
    }
    cfg_path = tmp_path / "kso.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_doc), encoding="utf-8")
    return cfg_path, wt


def test_session_config_only_affects_ops_hash(tmp_path: Path) -> None:
    cfg_path, _ = _make_git_workspace(tmp_path)
    cfg1 = load_kso_config(cfg_path)
    c1 = compute_contract_sha256(cfg1, "w1")
    o1 = compute_ops_sha256(cfg1, "w1")

    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    doc["session"]["max_compactions"] = 6
    cfg_path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    cfg2 = load_kso_config(cfg_path)
    assert compute_contract_sha256(cfg2, "w1") == c1
    assert compute_ops_sha256(cfg2, "w1") != o1


def test_incremental_transcript_parsers_antigravity_and_claude(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"

    # Antigravity format + incremental append + truncation reset
    agy = tmp_path / "transcript.jsonl"
    agy.write_text(
        json.dumps({"type": "PLANNER_RESPONSE", "input_tokens": 10000, "cache_read_tokens": 190000}) + "\n"
        + json.dumps({"type": "CHECKPOINT"}) + "\n",
        encoding="utf-8",
    )
    m1 = parse_transcript_incremental(agy, "antigravity", cache, "w1::g1::a")
    assert m1["steps"] == 1 and m1["compactions"] == 1 and m1["last_ctx_tokens"] == 200000

    with agy.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "PLANNER_RESPONSE", "input_tokens": 5000, "cache_read_tokens": 310000}) + "\n")
    m2 = parse_transcript_incremental(agy, "antigravity", cache, "w1::g1::a")
    assert m2["steps"] == 2 and m2["compactions"] == 1 and m2["last_ctx_tokens"] == 315000

    # Claude Code format: filter isSidechain=True, dedup message.id, detect compact_boundary
    cl = tmp_path / "claude.jsonl"
    cl.write_text(
        json.dumps({"type": "assistant", "isSidechain": True, "message": {"id": "sub1", "usage": {"input_tokens": 999999}}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 1000, "cache_read_input_tokens": 120000, "cache_creation_input_tokens": 5000}}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 1000, "cache_read_input_tokens": 120000, "cache_creation_input_tokens": 5000}}}) + "\n"
        + json.dumps({"type": "system", "subtype": "compact_boundary"}) + "\n",
        encoding="utf-8",
    )
    mc = parse_transcript_incremental(cl, "claude", cache, "w1::g1::c")
    assert mc["steps"] == 1 and mc["compactions"] == 1 and mc["last_ctx_tokens"] == 126000


def test_fenced_lease_dirty_patch_inflight_jobs_and_monotonic_generation(tmp_path: Path) -> None:
    cfg_path, wt = _make_git_workspace(tmp_path)
    cfg = load_kso_config(cfg_path)
    init_window_state(cfg, "w1", "s1", runtime_session_id="rt-uuid-1")

    # Register detached GPU bench job + keepalive
    manage_inflight_job(
        cfg, "w1", "register", session_id="s1", job_id="seq42", target_key="op1::h100_sxm",
        gpu="h100_sxm", kind="bench", code_ref="HEAD+dirty", result_path="/tmp/seq42.log", poll_cmd="tail /tmp/seq42.log"
    )
    manage_inflight_job(cfg, "w1", "register", session_id="s1", job_id="ka1", kind="keepalive", host="pod-0")

    # Dirty worktree blocks prepare unless --allow-dirty or --wip-commit
    (wt / "kernel.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(KsoStateError) as exc_dirty:
        prepare_handoff(cfg, "w1", "s1", allow_dirty=False)
    assert exc_dirty.value.code == "WORKTREE_DIRTY"

    prep = prepare_handoff(cfg, "w1", "s1", allow_dirty=True)
    assert prep["fenced"] is True
    assert Path(prep["dirty_patch"]["patch_path"]).is_file()
    assert len(Path(prep["handoff_doc"]).read_text(encoding="utf-8").splitlines()) <= 80
    assert len(Path(prep["handoff_prompt"]).read_text(encoding="utf-8").splitlines()) <= 25

    # Fenced old session cannot mutate even if handoff_expires_at is in the past
    sp = state_path_for_window(cfg, "w1")
    st = load_state(sp)
    st["lease"]["handoff_expires_at"] = 1.0
    sp.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(KsoStateError) as exc_fence:
        select_next(cfg, "w1", session_id="s1")
    assert exc_fence.value.exit_code == EXIT_LEASE_CONFLICT
    assert exc_fence.value.code == "LEASE_FENCED"

    # Acquire or claim without valid token must be rejected
    with pytest.raises(KsoStateError) as exc_tok:
        lease_action(cfg, "w1", "acquire", "s2")
    assert exc_tok.value.code == "HANDOFF_TOKEN_REQUIRED"

    # Valid claim bumps generation to 2 and surfaces pending_inflight_jobs (excluding keepalive)
    claimed = lease_action(cfg, "w1", "claim", "s2", handoff_token=prep["handoff_token"], runtime_session_id="rt-uuid-2")
    assert claimed["generation"] == 2 and claimed["fenced"] is False
    nxt = select_next(cfg, "w1", session_id="s2")
    assert [j["job_id"] for j in nxt["pending_inflight_jobs"]] == ["seq42"]
    assert [j["job_id"] for j in nxt["active_keepalives"]] == ["ka1"]
    assert "seq42" in nxt["next_action"]

    # Monotonic generation survives release
    rel = lease_action(cfg, "w1", "release", "s2")
    assert rel["generation"] == 2


def test_spawner_requires_explicit_model_and_keeps_fence_on_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path, _ = _make_git_workspace(tmp_path, session_extra={"runtime": "antigravity", "auto_spawn": True})
    cfg = load_kso_config(cfg_path)
    init_window_state(cfg, "w1", "s1")
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "127.0.0.1:19999")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "tok")

    # Missing model -> rolls back fence cleanly
    with pytest.raises(KsoStateError) as exc_m:
        execute_handoff(cfg, "w1", "s1")
    assert exc_m.value.code == "MODEL_REQUIRED"
    assert load_state(state_path_for_window(cfg, "w1"))["lease"]["fenced"] is False

    # Socket timeout -> MUST keep fence (never blind rollback)
    with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError(TimeoutError("timed out"))):
        res = execute_handoff(cfg, "w1", "s1", model_override="pro")
    assert res["spawn_status"] == "SPAWN_UNCERTAIN_FENCED"
    assert load_state(state_path_for_window(cfg, "w1"))["lease"]["fenced"] is True
    rb = rollback_handoff(cfg, "w1", "s1")
    assert rb["rolled_back"] is True


def test_hooks_stdlib_isolation_and_cli_health_exit_codes(tmp_path: Path) -> None:
    cfg_path, _ = _make_git_workspace(tmp_path)
    cfg = load_kso_config(cfg_path)
    init_window_state(cfg, "w1", "s1", runtime_session_id="rt-win-1")

    # Install hooks into isolated temp dir and run them with bare python3 (no PYTHONPATH)
    inst = install_skills(custom_dir=tmp_path / "skills", with_hooks=True)
    stop_hook = Path(inst["hooks"]["stop_guard_path"])
    ctx_hook = Path(inst["hooks"]["context_guard_path"])
    assert stop_hook.is_file() and ctx_hook.is_file()

    env_clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env_clean["KSO_RUNS_DIR"] = str(tmp_path / "kso_runs")

    # Unrelated sibling runtime session must NOT be blocked by w1
    r_other = subprocess.run(
        [sys.executable, str(stop_hook)],
        input=json.dumps({"conversationId": "rt-other-sibling"}),
        text=True, capture_output=True, env=env_clean,
    )
    assert r_other.returncode == 0

    # Matching runtime session IS reminded while active, then allowed (EXIT=0) once fenced for handoff
    r_self = subprocess.run(
        [sys.executable, str(stop_hook)],
        input=json.dumps({"conversationId": "rt-win-1"}),
        text=True, capture_output=True, env=env_clean,
    )
    assert r_self.returncode == 2
    prepare_handoff(cfg, "w1", "s1")
    r_fenced = subprocess.run(
        [sys.executable, str(stop_hook)],
        input=json.dumps({"conversationId": "rt-win-1"}),
        text=True, capture_output=True, env=env_clean,
    )
    assert r_fenced.returncode == 0

    # context_guard writes Claude sidecar and emits rotation message when threshold exceeded
    tr = tmp_path / "cl_tr.jsonl"
    tr.write_text(
        json.dumps({"type": "system", "subtype": "compact_boundary"}) + "\n"
        + json.dumps({"type": "system", "subtype": "compact_boundary"}) + "\n"
        + json.dumps({"type": "system", "subtype": "compact_boundary"}) + "\n"
        + json.dumps({"type": "assistant", "message": {"id": "a1", "usage": {"input_tokens": 50000}}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"id": "a2", "usage": {"input_tokens": 60000}}}) + "\n",
        encoding="utf-8",
    )
    env_clean["KSO_MAX_COMPACTIONS"] = "3"
    r_ctx = subprocess.run(
        [sys.executable, str(ctx_hook)],
        input=json.dumps({"hook_event_name": "PreCompact", "session_id": "cl-1", "transcript_path": str(tr)}),
        text=True, capture_output=True, env=env_clean,
    )
    assert r_ctx.returncode == 0
    assert (tmp_path / "kso_runs" / ".kso_claude_session_cl-1.json").is_file()

    # CLI handoff status returns EXIT_MUST_ROTATE (11)
    rc = cli_main(["handoff", "status", "--config", str(cfg_path), "--window", "w1", "--transcript", str(tr)])
    assert rc == EXIT_MUST_ROTATE
    h = inspect_session_health(cfg, "w1", transcript_path=str(tr))
    assert h["status"] == "MUST_ROTATE" and h["metrics"]["compactions"] == 3

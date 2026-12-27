"""Tests for state.py, audit.py, and stop_guard.py (F1, F3, B1, B3, R2-3, R2-S1)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from kernel_sol_opt.audit import audit_window, path_matches_rule
from kernel_sol_opt.config import load_kso_config
from kernel_sol_opt.state import (
    KsoStateError,
    check_stop,
    init_window_state,
    lease_action,
    override_action,
    record_gate_result,
    sync_round_to_state,
)


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    (root / "src" / "kernels").mkdir(parents=True)
    (root / "src" / "comm").mkdir(parents=True)
    (root / "src" / "kernels" / "norm.py").write_text("def norm(x): return x\n", encoding="utf-8")
    (root / "src" / "kernels" / "rmsnorm.py").write_text("def rmsnorm(x): return x\n", encoding="utf-8")
    (root / "src" / "comm" / "ep.py").write_text("def ep(x): return x\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True)


def _write_cfg(root: Path) -> Path:
    cfg = {
        "schema_version": 3,
        "project": {
            "name": "demo-kernels",
            "source_paths": ["src/"],
            "base_ref": "main",
            "forbid_env_prefixes": ["TMP_DEBUG_"],
        },
        "hardware": {"hold_cmd": "echo hold", "stop_cmd": "echo stop", "list_cmd": "echo 0"},
        "paths": {"runs_dir": "./kso_runs", "live_rounds_dir": "./kso_runs/live_rounds"},
        "windows": [
            {
                "tag": "w2d",
                "worktree": ".",
                "state_file": "./kso_runs/state_w2d.json",
                "gpus": ["h100_sxm"],
                "owned_files": ["src/kernels/"],
                "forbidden_files": ["src/comm/"],
                "targets": [
                    {
                        "id": "norm_op",
                        "name": "Norm",
                        "category": "single_2d",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "gpus": ["h100_sxm"],
                        "priority": "P0",
                        "budget_accept_rounds": 1,
                        "depends_files": ["src/kernels/norm.py"],
                    }
                ],
            }
        ],
        "gates": {
            "L0_STATIC": {"gpus": 0, "required_for_s3": True, "cmd": "true"},
            "L1_OP_2D": {"gpus": 1, "required_for_s3": True, "cmd": "true"},
        },
    }
    p = root / "kso.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def test_path_matches_rule_no_substring_false_positive_r2_3() -> None:
    assert path_matches_rule("src/kernels/norm.py", "norm.py") is True
    assert path_matches_rule("src/kernels/rmsnorm.py", "norm.py") is False
    assert path_matches_rule("src/comm/ep.py", "src/comm/") is True


def test_audit_enforces_forbidden_env_and_synthetic_f1(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    cfg = load_kso_config(_write_cfg(tmp_path))
    assert audit_window(cfg, "w2d")["passed"] is True

    # Edit forbidden file + inject forbidden env prefix + synthetic marker -> must FAIL!
    (tmp_path / "src" / "comm" / "ep.py").write_text("TMP_DEBUG_FLAG = 1\nsynthetic_data = True\n", encoding="utf-8")
    res = audit_window(cfg, "w2d")
    assert res["passed"] is False
    rules = {v["rule"] for v in res["windows"][0]["violations"]}
    assert {"forbidden_file", "forbidden_env_prefix", "synthetic_data_marker"}.issubset(rules)


def test_audit_per_window_base_ref_isolates_ancestor_commits(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    subprocess.run(["git", "checkout", "-b", "feat/arch"], cwd=tmp_path, check=True, capture_output=True)
    # Ancestor commit on a feature branch touches forbidden file src/comm/ep.py
    (tmp_path / "src" / "comm" / "ep.py").write_text("def ep(x): return x + 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "ancestor arch bringup"], cwd=tmp_path, check=True, capture_output=True)
    ancestor_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()

    # Global project.base_ref=main flags ancestor commit; per-window base_ref=ancestor_head stays clean!
    cfg_path = _write_cfg(tmp_path)
    cfg_global = load_kso_config(cfg_path)
    assert audit_window(cfg_global, "w2d")["passed"] is False

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["windows"][0]["base_ref"] = ancestor_head
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg_scoped = load_kso_config(cfg_path)
    assert audit_window(cfg_scoped, "w2d")["passed"] is True

    # New uncommitted edit to owned file stays clean, while new edit to forbidden file still fails
    (tmp_path / "src" / "kernels" / "norm.py").write_text("def norm(x): return x * 2\n", encoding="utf-8")
    assert audit_window(cfg_scoped, "w2d")["passed"] is True
    (tmp_path / "src" / "comm" / "ep.py").write_text("def ep(x): return x + 2\n", encoding="utf-8")
    assert audit_window(cfg_scoped, "w2d")["passed"] is False


def test_partitioned_hash_and_lease_security_f3_r2_s1(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    cfg_path = _write_cfg(tmp_path)
    cfg = load_kso_config(cfg_path)
    init_window_state(cfg, "w2d", session_id="s1")

    # Mutate operational hold_cmd -> ops_sha256 warns, does NOT raise CONTRACT_TAMPERED!
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["hardware"]["hold_cmd"] = "echo new_hold"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg2 = load_kso_config(cfg_path)
    assert check_stop(cfg2, "w2d")["exit_code"] == 2  # still blocked, no tamper error

    # Empty or wrong session must fail with EXIT=4 (LEASE_HELD_BY_OTHER)
    with pytest.raises(KsoStateError) as ei:
        lease_action(cfg2, "w2d", "handoff", session_id="")
    assert ei.value.exit_code == 4

    # Escalate before BUDGET_ESCALATE must fail!
    conf = tmp_path / "confirm.txt"
    conf.write_text("Approved by human reviewer after inspecting ncu trace.", encoding="utf-8")
    with pytest.raises(KsoStateError, match="BUDGET_ESCALATE"):
        override_action(cfg2, "w2d", "escalate", session_id="s1", target_id="norm_op", confirm_file=str(conf))

    # Mutate immutable target priority -> CONTRACT_TAMPERED (EXIT=2)!
    raw["windows"][0]["targets"][0]["priority"] = "P2"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg3 = load_kso_config(cfg_path)
    with pytest.raises(KsoStateError) as ei2:
        check_stop(cfg3, "w2d")
    assert ei2.value.code == "CONTRACT_TAMPERED"


def test_s3_git_head_gate_lock_reopen_and_stop_guard_b1_b3_r2_3(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    cfg = load_kso_config(_write_cfg(tmp_path))
    init_window_state(cfg, "w2d", session_id="s1")

    # Clear S2 -> check_stop MUST still fail (EXIT=2) because S3 gates not passed (B1)!
    sync_round_to_state(
        cfg,
        "w2d",
        "s1",
        {
            "gpu": "h100_sxm",
            "round": 1,
            "verdict": "ALLOW_STOP",
            "input_path": str(tmp_path / "r1.json"),
            "items": [{"id": "norm_op", "status": "DONE_SOL", "speedup": 1.3, "sol_practical_pct": 95.0}],
        },
    )
    assert check_stop(cfg, "w2d")["exit_code"] == 2

    # Stop guard hook MUST also block before S3 gates pass!
    env = {**os.environ, "KSO_RUNS_DIR": str(tmp_path / "kso_runs")}
    hook = Path(__file__).resolve().parent.parent / "kernel_sol_opt" / "hooks" / "stop_guard.py"
    p_hook = subprocess.run([sys.executable, str(hook)], env=env, capture_output=True, text=True)
    assert p_hook.returncode == 2

    # Pass both S3 gates on clean HEAD -> check_stop EXIT=0 & stop_guard EXIT=0!
    record_gate_result(cfg, "w2d", "s1", "L0_STATIC", True, 0, "true")
    record_gate_result(cfg, "w2d", "s1", "L1_OP_2D", True, 0, "true")
    assert check_stop(cfg, "w2d")["exit_code"] == 0
    assert subprocess.run([sys.executable, str(hook)], env=env, capture_output=True, text=True).returncode == 0

    # Unrelated file rmsnorm.py must NOT trigger reopen-affected on norm.py (R2-3)!
    r_aff = override_action(cfg, "w2d", "reopen-affected", session_id="s1", changed_files=["src/kernels/rmsnorm.py"], apply=True)
    assert r_aff["detail"]["affected"] == []
    assert check_stop(cfg, "w2d")["exit_code"] == 0

    # Explicit reopen AFTER COMPLETED must roll back to S2_SEARCH_LOOP and block check_stop (R2-3 + B3)!
    override_action(cfg, "w2d", "reopen", session_id="s1", target_id="norm_op", reason="Coupling bubble exposed in 3D")
    cs = check_stop(cfg, "w2d")
    assert cs["exit_code"] == 2
    assert cs["stage"] == "S2_SEARCH_LOOP"

    # Re-clear S2, pass S3, then make a new git commit -> stale git_head MUST block check_stop (B3)!
    sync_round_to_state(
        cfg,
        "w2d",
        "s1",
        {
            "gpu": "h100_sxm",
            "round": 2,
            "verdict": "ALLOW_STOP",
            "input_path": str(tmp_path / "r2.json"),
            "items": [{"id": "norm_op", "status": "DONE_SOL", "speedup": 1.35, "sol_practical_pct": 96.0}],
        },
    )
    record_gate_result(cfg, "w2d", "s1", "L0_STATIC", True, 0, "true")
    record_gate_result(cfg, "w2d", "s1", "L1_OP_2D", True, 0, "true")
    assert check_stop(cfg, "w2d")["exit_code"] == 0

    (tmp_path / "src" / "kernels" / "norm.py").write_text("def norm(x): return x * 1.0\n", encoding="utf-8")
    assert check_stop(cfg, "w2d")["exit_code"] == 2  # dirty tree invalidates S3!
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "post-gate tweak"], cwd=tmp_path, check=True, capture_output=True)
    assert check_stop(cfg, "w2d")["exit_code"] == 2  # stale git_head invalidates S3!

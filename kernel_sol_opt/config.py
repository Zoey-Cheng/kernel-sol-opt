"""Single-source `kso.yaml` v3 schema loader, validator, and partitioned contract hasher."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

VALID_CATEGORIES = ("single_2d", "multi_serial", "onchip_coupled", "comm_3d")
VALID_TRACKS = ("forward_0ulp", "backward_tol")
VALID_PRIORITIES = ("P0", "P1", "P2")
VALID_COMM_MODES = ("ce_sharp", "sm_only")
VALID_GATE_LEVELS = ("L0_STATIC", "L1_OP_2D", "L2_OP_3D", "L3_ENGINE_INFER", "L3_ENGINE_TRAIN", "L4_E2E")
VALID_SESSION_RUNTIMES = ("auto", "antigravity", "claude", "cmd", "manual")

DEFAULT_SESSION_CFG: dict[str, Any] = {
    "max_compactions": 4,
    "warn_ctx_tokens": 380000,
    "hard_ctx_tokens": 440000,
    "max_steps": 1200,
    "min_steps_before_rotate": 10,
    "min_cooldown_sec": 180,
    "max_rotations": 12,
    "handoff_ttl_sec": 300,
    "runtime": "auto",
    "auto_spawn": False,
    "model": None,
    "environment_id": None,
    "spawn_cmd": None,
    "sessions_index_file": None,
}


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_kso_config(path: Path | str) -> dict[str, Any]:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"kso.yaml not found: {p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"kso.yaml must be a YAML mapping: {p}")
    validate_kso_config(cfg)
    cfg["_config_path"] = str(p)
    cfg["_base_dir"] = str(p.parent)
    return cfg


def resolve_cfg_path(cfg: dict[str, Any], rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (Path(cfg.get("_base_dir", ".")) / p).resolve()


def validate_kso_config(cfg: dict[str, Any]) -> None:
    if int(cfg.get("schema_version", 0)) != 3:
        raise ValueError("kso.yaml requires schema_version: 3")
    proj = cfg.get("project")
    if not isinstance(proj, dict) or not proj.get("name"):
        raise ValueError("kso.yaml requires project.name")
    windows = cfg.get("windows")
    if not isinstance(windows, list) or not windows:
        raise ValueError("kso.yaml requires at least one window in windows[]")
    seen_tags: set[str] = set()
    for w in windows:
        if not isinstance(w, dict) or not w.get("tag"):
            raise ValueError("Each window requires a non-empty tag")
        tag = str(w["tag"])
        if tag in seen_tags:
            raise ValueError(f"Duplicate window tag: {tag}")
        seen_tags.add(tag)
        targets = w.get("targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"Window '{tag}' requires non-empty targets[]")
        seen_tids: set[str] = set()
        for t in targets:
            if not isinstance(t, dict) or not t.get("id"):
                raise ValueError(f"Window '{tag}' target missing id")
            tid = str(t["id"])
            if tid in seen_tids:
                raise ValueError(f"Duplicate target id '{tid}' in window '{tag}'")
            seen_tids.add(tid)
            cat = str(t.get("category", "single_2d"))
            if cat not in VALID_CATEGORIES:
                raise ValueError(f"Target '{tid}' invalid category '{cat}'; expected one of {VALID_CATEGORIES}")
            track = str(t.get("track", "forward_0ulp"))
            if track not in VALID_TRACKS:
                raise ValueError(f"Target '{tid}' invalid track '{track}'; expected one of {VALID_TRACKS}")
            prio = str(t.get("priority", "P1")).upper()
            if prio not in VALID_PRIORITIES:
                raise ValueError(f"Target '{tid}' invalid priority '{prio}'")
            gpus = t.get("gpus") or w.get("gpus") or []
            if not isinstance(gpus, list) or not gpus:
                raise ValueError(f"Target '{tid}' in window '{tag}' requires non-empty gpus[]")

    gates = cfg.get("gates")
    if not isinstance(gates, dict) or not gates:
        raise ValueError("kso.yaml requires gates{} with at least one required_for_s3 gate")
    req_gates = required_s3_gates(cfg)
    if not req_gates:
        raise ValueError("kso.yaml must mark at least one gate with required_for_s3: true")
    for lvl, g in gates.items():
        if lvl not in VALID_GATE_LEVELS:
            raise ValueError(f"Unknown gate level '{lvl}'; expected one of {VALID_GATE_LEVELS}")
        if not isinstance(g, dict) or not str(g.get("cmd", "")).strip():
            raise ValueError(f"Gate '{lvl}' requires a non-empty cmd")

    def _validate_session_block(sb: Any, scope: str) -> None:
        if sb is None:
            return
        if not isinstance(sb, dict):
            raise ValueError(f"{scope} must be a YAML mapping")
        rt = str(sb.get("runtime", "auto")).lower()
        if rt not in VALID_SESSION_RUNTIMES:
            raise ValueError(f"{scope}.runtime invalid '{rt}'; expected one of {VALID_SESSION_RUNTIMES}")

    _validate_session_block(cfg.get("session"), "session")
    for w in windows:
        _validate_session_block(w.get("session"), f"window '{w.get('tag')}'.session")


def get_session_config(cfg: dict[str, Any], window_tag: str | None = None) -> dict[str, Any]:
    """Resolve effective operational session/handoff settings (defaults -> global -> window)."""
    out = dict(DEFAULT_SESSION_CFG)
    if isinstance(cfg.get("session"), dict):
        out.update(cfg["session"])
    if window_tag:
        w = get_window(cfg, window_tag)
        if isinstance(w.get("session"), dict):
            out.update(w["session"])
    out["runtime"] = str(out.get("runtime", "auto")).lower()
    return out


def get_window(cfg: dict[str, Any], tag: str) -> dict[str, Any]:
    for w in cfg.get("windows", []):
        if str(w.get("tag")) == tag:
            return w
    raise KeyError(f"Window tag '{tag}' not found in kso.yaml")


def required_s3_gates(cfg: dict[str, Any], window_tag: str | None = None) -> list[str]:
    if window_tag:
        w = get_window(cfg, window_tag)
        if w.get("required_s3_gates"):
            return [str(x) for x in w["required_s3_gates"]]
    gates = cfg.get("gates", {})
    return sorted(lvl for lvl, g in gates.items() if isinstance(g, dict) and bool(g.get("required_for_s3", False)))


def compute_contract_sha256(cfg: dict[str, Any], window_tag: str) -> str:
    """Hash ONLY the immutable optimization contract for a window.

    Operational settings (cluster commands, paths, specs_overlay, gate shell tweaks)
    are hashed separately via `compute_ops_sha256` so ops edits never false-trigger
    CONTRACT_TAMPERED.
    """
    w = get_window(cfg, window_tag)
    normalized_targets = []
    for t in w.get("targets", []):
        entry = {
            "id": str(t["id"]),
            "name": str(t.get("name") or t["id"]),
            "category": str(t.get("category", "single_2d")),
            "op_subtype": str(t.get("op_subtype", "")),
            "precision": str(t.get("precision", "bf16")),
            "track": str(t.get("track", "forward_0ulp")),
            "gpus": sorted(str(g).lower() for g in (t.get("gpus") or w.get("gpus") or [])),
            "priority": str(t.get("priority", "P1")).upper(),
            "e2e_share": round(float(t.get("e2e_share", 0.1)), 6),
            "budget_accept_rounds": int(t.get("budget_accept_rounds", 6)),
            "comm_mode": str(t.get("comm_mode", "ce_sharp")).lower(),
            "small_m_latency": bool(t.get("small_m_latency", False)),
            "needs_r0_bringup": bool(t.get("needs_r0_bringup", False)),
            "depends_files": sorted(str(f) for f in t.get("depends_files", [])),
        }
        # Sparse hashing for newer optional contract fields (preserves exact hash on legacy configs)
        for opt_k in ("layer", "base_class"):
            if t.get(opt_k) is not None:
                entry[opt_k] = str(t[opt_k]).lower()
        for opt_b in (
            "require_unfused_accounting",
            "sota_required",
            "sota_require_provenance",
            "require_benchmark_receipt",
        ):
            if opt_b in t:
                entry[opt_b] = bool(t[opt_b])
        normalized_targets.append(entry)
    normalized_targets.sort(key=lambda x: x["id"])
    contract: dict[str, Any] = {
        "schema_version": 3,
        "window_tag": window_tag,
        "e2e_gain_floor_pct": round(float(w.get("e2e_gain_floor_pct", 0.3)), 6),
        "owned_files": sorted(str(f) for f in w.get("owned_files", [])),
        "forbidden_files": sorted(str(f) for f in w.get("forbidden_files", [])),
        "required_s3_gates": required_s3_gates(cfg, window_tag),
        "targets": normalized_targets,
    }
    for opt_wb in ("require_unfused_accounting", "sota_require_provenance", "require_benchmark_receipt"):
        if opt_wb in w:
            contract[opt_wb] = bool(w[opt_wb])
    dep_wins = sorted(str(x) for x in (w.get("depends_windows") or []) if str(x))
    if dep_wins:
        contract["depends_windows"] = dep_wins
    return _canonical_sha256(contract)


def compute_ops_sha256(cfg: dict[str, Any], window_tag: str) -> str:
    """Audit-only hash for mutable operational settings (cluster commands, gate cmds, paths)."""
    w = get_window(cfg, window_tag)
    ops = {
        "project": cfg.get("project", {}),
        "hardware": cfg.get("hardware", {}),
        "paths": cfg.get("paths", {}),
        "gates": cfg.get("gates", {}),
        "session": get_session_config(cfg, window_tag),
        "worktree": w.get("worktree"),
        "base_ref": w.get("base_ref"),
        "state_file": w.get("state_file"),
    }
    return _canonical_sha256(ops)


def generate_template_yaml(project_name: str = "my-gpu-kernels") -> str:
    return f"""# Single-source workspace contract for kernel-sol-opt (v3)
schema_version: 3

project:
  name: "{project_name}"
  source_paths: ["src/"]
  base_ref: "main"
  real_data_manifest: "./data/real_data_manifest.json"
  forbid_env_prefixes: []

hardware:
  specs_overlay: null
  hold_cmd: "echo 'Replace with your GPU reservation command'"
  stop_cmd: "echo 'Replace with your GPU release command'"
  list_cmd: "echo '0'"

paths:
  runs_dir: "./kso_runs"
  live_rounds_dir: "./kso_runs/live_rounds"
  dead_ends_file: "./kso_runs/dead_ends.jsonl"
  board_html: "./kso_runs/live_board.html"

windows:
  - tag: "gpu_2d"
    title: "Window 1 · 2D Single-GPU (Pure Compute & Fused)"
    worktree: "./kso_runs/wt_2d"
    state_file: "./kso_runs/state_2d.json"
    gpus: ["h100_sxm"]
    e2e_gain_floor_pct: 0.3
    require_unfused_accounting: true
    sota_require_provenance: true
    owned_files: ["src/kernels/"]
    forbidden_files: ["src/comm/"]
    targets:
      - id: "moe_prefill_fp8"
        name: "MoE Prefill FP8"
        category: "multi_serial"
        op_subtype: "tc_moe_fp8"
        precision: "fp8"
        track: "forward_0ulp"
        gpus: ["h100_sxm"]
        priority: "P0"
        e2e_share: 0.25
        budget_accept_rounds: 6
        needs_r0_bringup: false
        depends_files: ["src/kernels/moe_fp8.py"]

  - tag: "gpu_3d"
    title: "Window 2 · 3D Multi-GPU (Comm & Overlap)"
    worktree: "./kso_runs/wt_3d"
    state_file: "./kso_runs/state_3d.json"
    gpus: ["h100_sxm"]
    e2e_gain_floor_pct: 0.3
    depends_windows: ["gpu_2d"]
    owned_files: ["src/comm/"]
    forbidden_files: ["src/kernels/"]
    targets:
      - id: "ep8_all2all_overlap"
        name: "EP8 FP8 Forward Overlap"
        category: "comm_3d"
        op_subtype: "comm_3d"
        precision: "fp8"
        track: "forward_0ulp"
        gpus: ["h100_sxm"]
        priority: "P0"
        e2e_share: 0.30
        comm_mode: "ce_sharp"
        budget_accept_rounds: 6
        needs_r0_bringup: false
        depends_files: ["src/comm/ep_all2all.py", "src/kernels/moe_fp8.py"]

gates:
  L0_STATIC:
    gpus: 0
    required_for_s3: true
    cmd: "kso audit --config kso.yaml"
  L1_OP_2D:
    gpus: 1
    required_for_s3: true
    cmd: "pytest tests/kernels/ -k 'not comm' -q"
  L2_OP_3D:
    gpus: 8
    required_for_s3: true
    cmd: "pytest tests/kernels/ -k 'comm' -q"
  L3_ENGINE_INFER:
    gpus: 4
    required_for_s3: false
    cmd: "pytest tests/inference/ -q"
  L3_ENGINE_TRAIN:
    gpus: 8
    required_for_s3: false
    cmd: "pytest tests/training/ -q"
  L4_E2E:
    gpus: 8
    required_for_s3: false
    cmd: "pytest tests/e2e/ -q"
"""

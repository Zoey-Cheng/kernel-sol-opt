"""Unified `kso` CLI (11 crisp subcommands replacing 5 tools + 18 state subcommands [R2-S1])."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from kernel_sol_opt import __version__
from kernel_sol_opt.audit import audit_window
from kernel_sol_opt.config import (
    generate_template_yaml,
    get_window,
    load_kso_config,
    resolve_cfg_path,
)
from kernel_sol_opt.gate import run_declared_gate
from kernel_sol_opt.installer import install_skills
from kernel_sol_opt.judge import judge_round
from kernel_sol_opt.report import render_live_board
from kernel_sol_opt.sol import evaluate_spec, load_gpu_specs
from kernel_sol_opt.state import (
    KsoStateError,
    check_stop,
    init_window_state,
    lease_action,
    load_state,
    override_action,
    record_gate_result,
    select_next,
    state_path_for_window,
    sync_round_to_state,
    worktree_for_window,
)


def _jprint(obj: object) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _cmd_install(args: argparse.Namespace) -> int:
    res = install_skills(target=args.target, custom_dir=args.dest, with_hooks=args.with_hooks)
    _jprint(res)
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    if args.template:
        out = Path(args.out or "kso.yaml")
        if out.exists() and not args.force:
            raise KsoStateError(f"{out} already exists; pass --force to overwrite")
        out.write_text(generate_template_yaml(project_name=args.project_name), encoding="utf-8")
        _jprint({"created": str(out.resolve())})
        return 0
    cfg = load_kso_config(args.config)
    st = init_window_state(cfg, args.window, args.session, max_active=args.max_active, ttl_sec=args.ttl_sec, force=args.force)
    _jprint({"window_tag": st["window_tag"], "state_file": str(state_path_for_window(cfg, args.window)), "contract_sha256": st["contract_sha256"], "summary": st["summary"]})
    return 0


def _cmd_lease(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = lease_action(cfg, args.window, args.action, args.session, ttl_sec=args.ttl_sec, reason=args.reason or "")
    _jprint(res)
    return 0


def _cmd_next(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = select_next(cfg, args.window, session_id=args.session, max_active=args.max_active)
    _jprint(res)
    return 0


def _cmd_round(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    w = get_window(cfg, args.window)
    sp = state_path_for_window(cfg, args.window)
    state_doc = load_state(sp) if sp.is_file() else None
    if not args.dry_run and not args.session:
        raise KsoStateError("kso round requires --session <id> (or pass --dry-run)", exit_code=4)

    round_path = Path(args.input).resolve()
    round_doc = json.loads(round_path.read_text(encoding="utf-8"))
    runs_dir = resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./kso_runs"))
    live_dir = resolve_cfg_path(cfg, cfg.get("paths", {}).get("live_rounds_dir", "./kso_runs/live_rounds"))
    dead_ends = resolve_cfg_path(cfg, cfg.get("paths", {}).get("dead_ends_file", "./kso_runs/dead_ends.jsonl"))
    overlay = resolve_cfg_path(cfg, cfg.get("hardware", {}).get("specs_overlay"))
    assert runs_dir is not None and live_dir is not None
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (runs_dir / args.window / f"r{round_doc.get('round', 1)}")

    summary = judge_round(
        round_doc=round_doc,
        input_path=round_path,
        window_cfg=w,
        out_dir=out_dir,
        state_doc=state_doc,
        specs_overlay=overlay,
        dead_ends_path=dead_ends,
        live_dir=None if args.dry_run else live_dir,
        strict=(not args.allow_unverified),
        render_png=args.render_png,
    )

    if not args.dry_run and summary["exit_code"] != 3:
        sync_round_to_state(cfg, args.window, args.session, summary)
        board_out = resolve_cfg_path(cfg, cfg.get("paths", {}).get("board_html", "./kso_runs/live_board.html"))
        assert board_out is not None
        summary["board"] = render_live_board(live_dir, board_out, cfg=cfg)

    _jprint(summary)
    return int(summary["exit_code"])


def _cmd_gate(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    wt = worktree_for_window(cfg, args.window) if args.window else Path(cfg["_base_dir"])
    res = run_declared_gate(cfg, args.level, cwd=wt, dry_run=args.dry_run)
    if args.window and not args.dry_run:
        if not args.session:
            raise KsoStateError("kso gate with --window requires --session <id>", exit_code=4)
        msha = (res.get("manifest") or {}).get("sha256")
        st = record_gate_result(cfg, args.window, args.session, args.level, res["passed"], res["exit_code"], res["cmd"], manifest_sha=msha)
        res["state_summary"] = st["summary"]
    _jprint(res)
    return 0 if res["passed"] else 2


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = audit_window(cfg, window_tag=args.window, worktree_override=args.worktree)
    _jprint(res)
    return 0 if res["passed"] else 2


def _cmd_board(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config) if args.config else None
    if cfg:
        live_dir = Path(args.live_dir).resolve() if args.live_dir else resolve_cfg_path(cfg, cfg.get("paths", {}).get("live_rounds_dir", "./kso_runs/live_rounds"))
        out_path = Path(args.out).resolve() if args.out else resolve_cfg_path(cfg, cfg.get("paths", {}).get("board_html", "./kso_runs/live_board.html"))
    else:
        if not args.live_dir or not args.out:
            raise KsoStateError("kso board requires either --config kso.yaml or both --live-dir and --out")
        live_dir = Path(args.live_dir).resolve()
        out_path = Path(args.out).resolve()
    assert live_dir is not None and out_path is not None
    res = render_live_board(live_dir, out_path, cfg=cfg)
    _jprint(res)
    return 0


def _cmd_override(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    cfiles = [x.strip() for x in (args.changed_files or "").split(",") if x.strip()]
    res = override_action(
        cfg=cfg,
        window_tag=args.window,
        action=args.action,
        session_id=args.session,
        target_id=args.target,
        gpu=args.gpu,
        reason=args.reason or "",
        confirm_file=args.confirm_file,
        changed_files=cfiles,
        apply=args.apply,
        extend_budget=args.extend_budget,
    )
    _jprint(res)
    return 0


def _cmd_check_stop(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = check_stop(cfg, args.window)
    _jprint(res)
    return int(res["exit_code"])


def _cmd_sol(args: argparse.Namespace) -> int:
    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    gpu_specs = load_gpu_specs(specs_path=args.gpu_specs, overlay_path=args.specs_overlay)
    _jprint(evaluate_spec(spec, gpu_specs))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kso", description=f"kernel-sol-opt v{__version__} unified CLI")
    p.add_argument("--version", action="version", version=f"kso {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("install", help="Install packaged skills and optional stop-guard hook")
    sp.add_argument("--target", default="all", choices=["claude", "antigravity", "agents", "all"])
    sp.add_argument("--dest", default=None, help="Optional custom install root directory")
    sp.add_argument("--with-hooks", action="store_true")
    sp.set_defaults(func=_cmd_install)

    sp = sub.add_parser("init", help="Generate kso.yaml (--template) or initialize a window state")
    sp.add_argument("--template", action="store_true")
    sp.add_argument("--out", default="kso.yaml")
    sp.add_argument("--project-name", default="my-gpu-kernels")
    sp.add_argument("--config", default="kso.yaml")
    sp.add_argument("--window", default=None)
    sp.add_argument("--session", default=None)
    sp.add_argument("--max-active", type=int, default=2)
    sp.add_argument("--ttl-sec", type=int, default=3600)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=_cmd_init)

    sp = sub.add_parser("lease", help="Manage single-writer session lease")
    sp.add_argument("action", choices=["acquire", "renew", "release", "handoff", "claim"])
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", required=True)
    sp.add_argument("--ttl-sec", type=int, default=3600)
    sp.add_argument("--reason", default="")
    sp.set_defaults(func=_cmd_lease)

    sp = sub.add_parser("next", help="Resume, show status, and promote active targets")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", default=None)
    sp.add_argument("--max-active", type=int, default=2)
    sp.set_defaults(func=_cmd_next)

    sp = sub.add_parser("round", help="Judge round, render Roofline, sync state, and refresh live board")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--input", required=True)
    sp.add_argument("--session", default=None)
    sp.add_argument("--out-dir", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--render-png", action="store_true")
    sp.add_argument("--allow-unverified", action="store_true", help="Relax disk SHA checks (local dry-run only)")
    sp.set_defaults(func=_cmd_round)

    sp = sub.add_parser("gate", help="Verify real_data_manifest and execute L0-L4 gate from kso.yaml")
    sp.add_argument("--config", required=True)
    sp.add_argument("--level", required=True)
    sp.add_argument("--window", default=None)
    sp.add_argument("--session", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=_cmd_gate)

    sp = sub.add_parser("audit", help="Enforce owned_files, forbidden_files, env prefixes, and anti-synthetic rules")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", default=None)
    sp.add_argument("--worktree", default=None)
    sp.set_defaults(func=_cmd_audit)

    sp = sub.add_parser("board", help="Aggregate multi-window summaries into live HTML board")
    sp.add_argument("--config", default=None)
    sp.add_argument("--live-dir", default=None)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=_cmd_board)

    sp = sub.add_parser("override", help="Audited state overrides (r0-ready/reopen/reopen-affected/block/escalate/abort)")
    sp.add_argument("action", choices=["r0-ready", "reopen", "reopen-affected", "block", "escalate", "abort"])
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", required=True)
    sp.add_argument("--target", default=None)
    sp.add_argument("--gpu", default=None)
    sp.add_argument("--reason", default="")
    sp.add_argument("--confirm-file", default=None)
    sp.add_argument("--changed-files", default="")
    sp.add_argument("--apply", action="store_true")
    sp.add_argument("--extend-budget", type=int, default=0)
    sp.set_defaults(func=_cmd_override)

    sp = sub.add_parser("check-stop", help="Fail-closed check before releasing GPUs (EXIT=0 only when S2+S3 verified)")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.set_defaults(func=_cmd_check_stop)

    sp = sub.add_parser("sol", help="Compute theoretical & practical SOL bounds for an operator YAML spec")
    sp.add_argument("--spec", required=True)
    sp.add_argument("--gpu-specs", default=None)
    sp.add_argument("--specs-overlay", default=None)
    sp.set_defaults(func=_cmd_sol)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KsoStateError as exc:
        _jprint({"error": exc.code, "message": str(exc), "exit_code": exc.exit_code})
        return exc.exit_code
    except Exception as exc:
        _jprint({"error": type(exc).__name__, "message": str(exc), "exit_code": 2})
        return 2


if __name__ == "__main__":
    sys.exit(main())

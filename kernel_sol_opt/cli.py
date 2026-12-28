"""Unified `kso` CLI (12 crisp subcommands including context health & fenced auto-handoff)."""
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
from kernel_sol_opt.handover import (
    execute_handoff,
    inspect_session_health,
    manage_inflight_job,
    prepare_handoff,
    rollback_handoff,
)
from kernel_sol_opt.installer import install_skills
from kernel_sol_opt.judge import judge_round
from kernel_sol_opt.planner import build_dependency_plan, emit_kso_yaml_from_plan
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
    st = init_window_state(
        cfg,
        args.window,
        args.session,
        max_active=args.max_active,
        ttl_sec=args.ttl_sec,
        force=args.force,
        runtime_session_id=args.runtime_session_id,
    )
    _jprint({"window_tag": st["window_tag"], "state_file": str(state_path_for_window(cfg, args.window)), "contract_sha256": st["contract_sha256"], "summary": st["summary"]})
    return 0


def _cmd_lease(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = lease_action(
        cfg,
        args.window,
        args.action,
        args.session,
        ttl_sec=args.ttl_sec,
        reason=args.reason or "",
        handoff_token=args.handoff_token,
        runtime_session_id=args.runtime_session_id,
    )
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
    board_json_p = Path(args.board_json).resolve() if getattr(args, "board_json", None) else None
    if cfg:
        live_dir = Path(args.live_dir).resolve() if args.live_dir else resolve_cfg_path(cfg, cfg.get("paths", {}).get("live_rounds_dir", "./kso_runs/live_rounds"))
        out_path = Path(args.out).resolve() if args.out else resolve_cfg_path(cfg, cfg.get("paths", {}).get("board_html", "./kso_runs/live_board.html"))
    else:
        if not args.out or (not args.live_dir and not board_json_p):
            raise KsoStateError("kso board requires --config kso.yaml, or (--live-dir | --board-json) with --out")
        live_dir = Path(args.live_dir).resolve() if args.live_dir else None
        out_path = Path(args.out).resolve()
    plan_doc = None
    if getattr(args, "plan", None):
        plan_doc = json.loads(Path(args.plan).resolve().read_text(encoding="utf-8"))
    assert out_path is not None
    res = render_live_board(
        live_dir,
        out_path,
        cfg=cfg,
        plan_doc=plan_doc,
        render_png=bool(getattr(args, "render_png", False)),
        board_json_path=board_json_p,
    )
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


def _cmd_handoff(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    act = args.handoff_cmd
    if act == "status":
        res = inspect_session_health(
            cfg,
            args.window,
            transcript_path=args.transcript,
            runtime_session_id=args.runtime_session_id,
        )
        _jprint(res)
        return int(res["exit_code"])
    if act == "job":
        res = manage_inflight_job(
            cfg=cfg,
            window_tag=args.window,
            action=args.job_action,
            session_id=args.session,
            job_id=args.job_id,
            target_key=args.target_key,
            gpu=args.gpu,
            kind=args.kind,
            host=args.host or "",
            handle=args.handle or "",
            code_ref=args.code_ref or "",
            hypothesis_id=args.hypothesis_id or "",
            poll_cmd=args.poll_cmd or "",
            collect_cmd=args.collect_cmd or "",
            result_path=args.result_path or "",
            timeout_sec=args.timeout_sec,
            status=args.status or "running",
            note=args.note or "",
        )
        _jprint(res)
        return 0
    if act == "prepare":
        res = prepare_handoff(
            cfg=cfg,
            window_tag=args.window,
            session_id=args.session,
            reason=args.reason or "context_rotation",
            allow_dirty=args.allow_dirty,
            wip_commit=args.wip_commit,
            force=args.force,
            transcript_path=args.transcript,
        )
        _jprint(res)
        return 0
    if act == "execute":
        spawn_flag = True if args.spawn else (False if args.no_spawn else None)
        res = execute_handoff(
            cfg=cfg,
            window_tag=args.window,
            session_id=args.session,
            reason=args.reason or "context_rotation",
            allow_dirty=args.allow_dirty,
            wip_commit=args.wip_commit,
            force=args.force,
            spawn=spawn_flag,
            runtime_override=args.runtime,
            model_override=args.model,
        )
        _jprint(res)
        return 0
    if act == "rollback":
        res = rollback_handoff(cfg, args.window, args.session, reason=args.reason or "manual_rollback")
        _jprint(res)
        return 0
    raise KsoStateError(f"Unknown handoff subcommand: {act}")


def _cmd_sol(args: argparse.Namespace) -> int:
    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    gpu_specs = load_gpu_specs(specs_path=args.gpu_specs, overlay_path=args.specs_overlay)
    _jprint(evaluate_spec(spec, gpu_specs))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = build_dependency_plan(
        repo_root=args.repo,
        package=args.package,
        topology_path=args.topology,
        gpu=args.gpu,
        gaps_path=args.gaps,
        trace_path=getattr(args, "trace", None),
    )
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.emit_kso_yaml:
        yp = Path(args.emit_kso_yaml).resolve()
        yp.parent.mkdir(parents=True, exist_ok=True)
        yp.write_text(
            emit_kso_yaml_from_plan(plan, window_tag=args.window_tag, gpu=args.gpu),
            encoding="utf-8",
        )
    _jprint(plan)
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
    sp.add_argument("--runtime-session-id", default=None)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=_cmd_init)

    sp = sub.add_parser("lease", help="Manage single-writer session lease")
    sp.add_argument("action", choices=["acquire", "renew", "release", "handoff", "claim"])
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", required=True)
    sp.add_argument("--ttl-sec", type=int, default=3600)
    sp.add_argument("--reason", default="")
    sp.add_argument("--handoff-token", default=None)
    sp.add_argument("--runtime-session-id", default=None)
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

    sp = sub.add_parser("board", help="Aggregate multi-window summaries, candidate matrix, and 2D/3D Roofline into live HTML board")
    sp.add_argument("--config", default=None)
    sp.add_argument("--live-dir", default=None)
    sp.add_argument("--board-json", default=None, help="Canonical single-source board.json exported by tools.sol_opt export-board")
    sp.add_argument("--plan", default=None, help="Optional kso plan JSON to merge planned candidates & 2D->3D couplings")
    sp.add_argument("--out", default=None)
    sp.add_argument("--render-png", action="store_true")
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

    sp = sub.add_parser("handoff", help="Context health check, detached GPU job tracking, and fenced auto-handover")
    hsub = sp.add_subparsers(dest="handoff_cmd", required=True)

    hs = hsub.add_parser("status", help="Inspect session context health & rotation readiness (EXIT 0/10/11/12)")
    hs.add_argument("--config", required=True)
    hs.add_argument("--window", required=True)
    hs.add_argument("--transcript", default=None)
    hs.add_argument("--runtime-session-id", default=None)
    hs.set_defaults(func=_cmd_handoff)

    hj = hsub.add_parser("job", help="Register/update/complete/list detached remote GPU jobs")
    hj.add_argument("job_action", choices=["register", "update", "complete", "list"])
    hj.add_argument("--config", required=True)
    hj.add_argument("--window", required=True)
    hj.add_argument("--session", default=None)
    hj.add_argument("--job-id", default=None)
    hj.add_argument("--target-key", default=None)
    hj.add_argument("--gpu", default=None)
    hj.add_argument("--kind", default="bench", choices=["bench", "ncu", "nsys", "gate", "keepalive"])
    hj.add_argument("--host", default="")
    hj.add_argument("--handle", default="")
    hj.add_argument("--code-ref", default="")
    hj.add_argument("--hypothesis-id", default="")
    hj.add_argument("--poll-cmd", default="")
    hj.add_argument("--collect-cmd", default="")
    hj.add_argument("--result-path", default="")
    hj.add_argument("--timeout-sec", type=int, default=3600)
    hj.add_argument("--status", default="running")
    hj.add_argument("--note", default="")
    hj.set_defaults(func=_cmd_handoff)

    hp = hsub.add_parser("prepare", help="Fence lease, snapshot dirty diff if allowed, and emit handoff pack")
    hp.add_argument("--config", required=True)
    hp.add_argument("--window", required=True)
    hp.add_argument("--session", required=True)
    hp.add_argument("--reason", default="context_rotation")
    hp.add_argument("--allow-dirty", action="store_true")
    hp.add_argument("--wip-commit", action="store_true")
    hp.add_argument("--force", action="store_true")
    hp.add_argument("--transcript", default=None)
    hp.set_defaults(func=_cmd_handoff)

    he = hsub.add_parser("execute", help="Prepare fenced handoff and optionally spawn successor session")
    he.add_argument("--config", required=True)
    he.add_argument("--window", required=True)
    he.add_argument("--session", required=True)
    he.add_argument("--reason", default="context_rotation")
    he.add_argument("--allow-dirty", action="store_true")
    he.add_argument("--wip-commit", action="store_true")
    he.add_argument("--force", action="store_true")
    he.add_argument("--spawn", action="store_true")
    he.add_argument("--no-spawn", action="store_true")
    he.add_argument("--runtime", default=None, choices=["auto", "antigravity", "claude", "cmd", "manual"])
    he.add_argument("--model", default=None)
    he.set_defaults(func=_cmd_handoff)

    hr = hsub.add_parser("rollback", help="Explicitly un-fence a prepared handoff (fenced holder only)")
    hr.add_argument("--config", required=True)
    hr.add_argument("--window", required=True)
    hr.add_argument("--session", required=True)
    hr.add_argument("--reason", default="manual_rollback")
    hr.set_defaults(func=_cmd_handoff)

    sp = sub.add_parser("sol", help="Compute theoretical & practical SOL bounds for an operator YAML spec")
    sp.add_argument("--spec", required=True)
    sp.add_argument("--gpu-specs", default=None)
    sp.add_argument("--specs-overlay", default=None)
    sp.set_defaults(func=_cmd_sol)

    sp = sub.add_parser("plan", help="Derive topology dependency graph, trace fusion candidates, and ordered optimization queue")
    sp.add_argument("--repo", default=".", help="Target repository root")
    sp.add_argument("--package", default=None, help="Python package name (auto-detected if omitted)")
    sp.add_argument("--topology", default=None, help="Optional declarative topology.yaml (couplings/fusions/gaps)")
    sp.add_argument("--gaps", default=None, help="Optional benchmark gap overrides YAML/JSON")
    sp.add_argument("--trace", default=None, help="Optional real profiler trace JSON to auto-mine adjacent fusion candidates")
    sp.add_argument("--gpu", default="b200")
    sp.add_argument("--out", default=None, help="Optional JSON output path")
    sp.add_argument("--emit-kso-yaml", default=None, help="Optional output path for generated kso.yaml skeleton")
    sp.add_argument("--window-tag", default="plan_campaign")
    sp.set_defaults(func=_cmd_plan)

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

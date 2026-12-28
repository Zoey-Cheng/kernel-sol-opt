"""Unit tests for SOLAR pre-hoc Unfused SOL, Fusion+Overlap priority, and fail-closed fusion_audit gate."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernel_sol_opt.gate import sha256_file
from kernel_sol_opt.judge import judge_round
from kernel_sol_opt.sol import compute_item_sol, evaluate_spec, load_gpu_specs
from kernel_sol_opt.state import init_window_state, sync_round_to_state


def _mk_prof(tmp_path: Path, name: str = "ncu_fa.rep", tool: str = "ncu") -> dict:
    p = tmp_path / name
    p.write_text("profiler counters: dram=82% sm_pipe=74% overlap=68%", encoding="utf-8")
    return {"tool": tool, "path": str(p), "sha256": sha256_file(p)}


def _mk_signoff(tmp_path: Path, tid: str, attested: bool = False, embedded: dict | None = None, name: str = "signoff.json") -> str:
    doc: dict = {"target_id": tid, "signed": True, "verdict": "DONE_WALL"}
    if attested:
        doc["fusion_audit_verified"] = True
    if embedded is not None:
        doc["fusion_audit"] = embedded
    p = tmp_path / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return str(p)


def _mk_dead_ends(tmp_path: Path, tid: str, gpu: str, prof: dict, fused_proto: bool = False) -> Path:
    de = tmp_path / f"dead_ends_{tid}.jsonl"
    rows = [
        {
            "target_id": tid,
            "gpu": gpu,
            "floor_revision": 1,
            "round": 1,
            "hypothesis_id": "h_tune_tile",
            "vs_prev_ci": {"lo": 0.99, "hi": 1.004},
            "profiler_artifact": prof,
        },
        {
            "target_id": tid,
            "gpu": gpu,
            "floor_revision": 1,
            "round": 2,
            "hypothesis_id": "h_fused_proto",
            "vs_prev_ci": {"lo": 0.92, "hi": 0.985},
            "profiler_artifact": prof,
            "fused_prototype": fused_proto,
        },
    ]
    de.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return de


def _valid_audit(prof: dict, reason_code: str = "smem_tmem_reg_overflow", ov_mech: str = "warp_specialized_tma_mma") -> dict:
    return {
        "non_fusible_reason_code": reason_code,
        "non_fusible_evidence": "Intermediate tile requires 288 KB SMEM exceeding 228 KB hardware limit per CTA.",
        "overlap_attempted": True,
        "overlap_mechanism": ov_mech,
        "overlap_evidence": "NCU pipe utilization shows 4-stage TMA async load overlapped with MMA tensor core issue.",
        "overlap_profiler_artifact": prof,
    }


def test_sol_prehoc_s1_subkernels_and_compute_bound_bytes_unfused() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]

    # 1. lat_us == 0 still computes pre-hoc Unfused SOL & fusion_gap_pct for S1 planning
    s1_spec = {
        "op": "fp8_moe_plan",
        "gpu": "b200",
        "category": "multi_serial",
        "precision": "fp8",
        "latency_floor_class": "multistage",
        "buckets": [
            {
                "name": "32k_bytes_unfused",
                "flops": 3.221225472e12,  # t_math_prac = 920.35 us
                "bytes_fused": 890961920.0,  # t_hbm_prac = 127.28 us (compute-bound!)
                "bytes_unfused": 4.89096192e9,  # +4 GB unfused intermediate HBM (+571.43 us)
                "lat_cur_us": 0.0,
            }
        ],
    }
    res = evaluate_spec(s1_spec, specs)
    b0 = res["buckets"][0]
    assert b0["sol_practical_pct"] is None
    # Compute-bound bytes_unfused MUST add (bytes_unfused - bytes_fused)/bw_prac -> 920.35 / (920.35 + 571.43) = 61.7%
    assert b0["unfused_sol_pct"] == pytest.approx(61.69, rel=1e-2)
    assert b0["fusion_gap_pct"] == pytest.approx(38.31, rel=1e-2)
    assert b0["fusion_priority"] is True

    # 2. sub_kernels uses simple floor (2.5us), NOT outer multistage floor (15us), and inherits precision
    m_sk = compute_item_sol(
        {
            "category": "multi_serial",
            "precision": "bf16",
            "latency_floor_class": "multistage",
            "flops": 1.0e9,
            "bytes_fused": 1.4e9,  # 200 us at 7 TB/s
            "sub_kernels": [
                {"flops": 5e8, "bytes": 1.4e9},  # 200 us
                {"flops": 5e8, "bytes": 1.4e9},  # 200 us -> total 400 us -> unfused 50%
            ],
            "lat_cur_us": 0.0,
        },
        b200,
    )
    assert m_sk["unfused_sol_pct"] == pytest.approx(50.0, rel=1e-3)
    assert m_sk["fusion_gap_pct"] == pytest.approx(50.0, rel=1e-3)


def test_2d_fusion_audit_blocks_done_wall_and_never_falls_through_to_done_budget(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path)
    wcfg = {
        "tag": "w2d_fa",
        "gpus": ["b200"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "gr_norm_bwd",
                "name": "GR Norm Bwd",
                "category": "multi_serial",
                "precision": "bf16",
                "track": "backward_tol",
                "gpus": ["b200"],
                "priority": "P1",  # Non-P0 with exhausted budget must NOT graduate via DONE_BUDGET!
                "e2e_share": 0.25,
                "budget_accept_rounds": 2,
            }
        ],
    }
    de = _mk_dead_ends(tmp_path, "gr_norm_bwd", "b200", prof, fused_proto=False)
    # t_sol_prac = 700MB / 7TB/s = 100 us; t_unfused_us = 166.67 us -> unfused = 60.0%, gap = 40.0%
    # lat_cur = 162.0 us -> sol_prac = 61.73% <= 60.0% + 3.0% (margin catches slight BW overshoot!)
    base_item = {
        "id": "gr_norm_bwd",
        "flops": 1.0e9,
        "bytes_fused": 7.0e8,
        "t_unfused_us": 166.6667,
        "lat_base_us": 200.0,
        "lat_cur_us": 162.0,
        "vs_base_ci": {"lo": 1.22, "hi": 1.25},
        "vs_prev_ci": {"lo": 0.995, "hi": 1.004},
        "budget_used_rounds": 2,
        "profiler_artifact": prof,
        "judge_signoff_path": _mk_signoff(tmp_path, "gr_norm_bwd", attested=False),
    }

    # Case A: Missing fusion_audit -> OPEN (NOT DONE_WALL and NOT DONE_BUDGET!)
    r_miss = {"gpu": "b200", "round": 3, "items": [dict(base_item)]}
    p_miss = tmp_path / "r_miss.json"
    p_miss.write_text(json.dumps(r_miss), encoding="utf-8")
    s_miss = judge_round(r_miss, p_miss, wcfg, tmp_path / "out_miss", dead_ends_path=de, strict=True)
    it_miss = s_miss["items"][0]
    assert s_miss["exit_code"] == 2
    assert it_miss["status"] == "OPEN"
    assert it_miss["fusion_audit_required"] is True
    assert it_miss["fusion_audit_verified"] is False
    assert it_miss["fusion_audit_status"] == "failed"
    assert "fusion_audit" in it_miss["reason"]

    # Case B: fusion_audit present but judge_signoff lacks fusion_audit_verified -> blocked in strict mode
    r_unatt = {"gpu": "b200", "round": 3, "items": [{**base_item, "fusion_audit": _valid_audit(prof)}]}
    s_unatt = judge_round(r_unatt, p_miss, wcfg, tmp_path / "out_unatt", dead_ends_path=de, strict=True)
    assert s_unatt["items"][0]["status"] == "OPEN"
    assert "judge_signoff must set fusion_audit_verified" in s_unatt["items"][0]["reason"]

    # Case C: fused_prototype_slower pointing to ordinary dead_end (fused_prototype=False) -> blocked!
    bad_proto_audit = _valid_audit(prof, reason_code="fused_prototype_slower")
    bad_proto_audit["prototype_hypothesis_id"] = "h_fused_proto"
    r_bad_proto = {
        "gpu": "b200",
        "round": 3,
        "items": [
            {
                **base_item,
                "judge_signoff_path": _mk_signoff(tmp_path, "gr_norm_bwd", attested=True, name="sign_att.json"),
                "fusion_audit": bad_proto_audit,
            }
        ],
    }
    s_bad_proto = judge_round(r_bad_proto, p_miss, wcfg, tmp_path / "out_bad_proto", dead_ends_path=de, strict=True)
    assert s_bad_proto["items"][0]["status"] == "OPEN"
    assert "fused_prototype=true" in s_bad_proto["items"][0]["reason"]

    # Case D: compute-sanitizer in overlap_profiler_artifact -> rejected!
    bad_ov = _valid_audit(prof)
    bad_ov["overlap_profiler_artifact"] = {**prof, "tool": "compute-sanitizer"}
    r_cs = {
        "gpu": "b200",
        "round": 3,
        "items": [
            {
                **base_item,
                "judge_signoff_path": _mk_signoff(tmp_path, "gr_norm_bwd", attested=True, name="sign_cs.json"),
                "fusion_audit": bad_ov,
            }
        ],
    }
    s_cs = judge_round(r_cs, p_miss, wcfg, tmp_path / "out_cs", dead_ends_path=de, strict=True)
    assert s_cs["items"][0]["status"] == "OPEN"
    assert "overlap_profiler_artifact rejected" in s_cs["items"][0]["reason"]

    # Case E: Valid fusion_audit + attested judge_signoff -> DONE_WALL + SVG diamond + HTML badge
    de_proto = _mk_dead_ends(tmp_path, "gr_norm_bwd", "b200", prof, fused_proto=True)
    r_ok = {
        "gpu": "b200",
        "round": 3,
        "items": [
            {
                **base_item,
                "judge_signoff_path": _mk_signoff(tmp_path, "gr_norm_bwd", attested=True, name="sign_ok.json"),
                "fusion_audit": bad_proto_audit,
            }
        ],
    }
    s_ok = judge_round(r_ok, p_miss, wcfg, tmp_path / "out_ok", dead_ends_path=de_proto, strict=True)
    it_ok = s_ok["items"][0]
    assert s_ok["exit_code"] == 0
    assert it_ok["status"] == "DONE_WALL"
    assert it_ok["fusion_audit_verified"] is True
    assert it_ok["fusion_audit_status"] == "verified"
    svg_txt = Path(s_ok["artifacts"]["svg"]).read_text(encoding="utf-8")
    html_txt = Path(s_ok["artifacts"]["html"]).read_text(encoding="utf-8")
    assert "<polygon points=" in svg_txt
    assert "Pre-hoc Unfused SOL" in svg_txt
    assert "fusion_audit</span>" in html_txt

    # Case F: Breaking past unfused_sol + 3.0% (68% > 63%) -> exempt from fusion_audit!
    r_bt = {"gpu": "b200", "round": 3, "items": [{**base_item, "lat_cur_us": 147.0}]}  # 68.0%
    s_bt = judge_round(r_bt, p_miss, wcfg, tmp_path / "out_bt", dead_ends_path=de, strict=True)
    assert s_bt["exit_code"] == 0
    assert s_bt["items"][0]["status"] == "DONE_WALL"
    assert s_bt["items"][0]["fusion_audit_required"] is False
    assert s_bt["items"][0]["fusion_audit_status"] == "exempt"


def test_3d_fusion_audit_trigger_exemption_and_serial_svg(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path, "nsys_ep.sqlite", tool="nsys")
    wcfg = {
        "tag": "w3d_fa",
        "gpus": ["b200"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "ep8_overlap",
                "name": "EP8 Hybrid Overlap",
                "category": "comm_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "comm_mode": "ce_sharp",
                "gpus": ["b200"],
                "priority": "P0",
                "e2e_share": 0.3,
            }
        ],
    }
    de = _mk_dead_ends(tmp_path, "ep8_overlap", "b200", prof, fused_proto=False)
    # t_local=4000, t_comm=3000 -> ideal=4000, serial=7000 -> unfused=57.14%, gap=42.86%
    item_serial = {
        "id": "ep8_overlap",
        "t_local_us": 4000.0,
        "t_comm_us": 3000.0,
        "t_local_theo_us": 3500.0,
        "t_comm_theo_us": 1500.0,
        "lat_base_us": 7200.0,
        "lat_cur_us": 6800.0,  # ratio=1.70, achieved=58.82% <= 60.14% -> triggers fusion_audit!
        "vs_base_ci": {"lo": 1.05, "hi": 1.07},
        "vs_prev_ci": {"lo": 0.995, "hi": 1.004},
        "profiler_artifact": prof,
        "judge_signoff_path": _mk_signoff(tmp_path, "ep8_overlap", attested=True),
    }
    p3 = tmp_path / "r3.json"
    p3.write_text(json.dumps({"gpu": "b200", "round": 3, "items": [item_serial]}), encoding="utf-8")

    # Without fusion_audit -> blocked!
    s_blk = judge_round({"gpu": "b200", "round": 3, "items": [item_serial]}, p3, wcfg, tmp_path / "out_3d_blk", dead_ends_path=de, strict=True)
    assert s_blk["items"][0]["status"] == "OPEN"
    assert s_blk["items"][0]["fusion_audit_required"] is True

    # With embedded fusion_audit inside judge_signoff -> DONE_WALL + gray dashed serial line in SVG
    fa = _valid_audit(prof, reason_code="comm_dependency_serialization", ov_mech="comm_compute_stream_overlap")
    item_ok = {**item_serial, "judge_signoff_path": _mk_signoff(tmp_path, "ep8_overlap", embedded=fa, name="sign_emb.json")}
    s_ok = judge_round({"gpu": "b200", "round": 3, "items": [item_ok]}, p3, wcfg, tmp_path / "out_3d_ok", dead_ends_path=de, strict=True)
    assert s_ok["exit_code"] == 0
    assert s_ok["items"][0]["status"] == "DONE_WALL"
    svg_3d = Path(s_ok["artifacts"]["svg"]).read_text(encoding="utf-8")
    assert "Gray Dashed=Serial Unfused" in svg_3d
    assert 'stroke="#5F5E5A"' in svg_3d

    # With genuine overlap (lat_cur=5000, ratio=1.25, achieved=80% > 60.14%) -> exempt!
    item_ov = {**item_serial, "lat_cur_us": 5000.0}
    s_ov = judge_round({"gpu": "b200", "round": 3, "items": [item_ov]}, p3, wcfg, tmp_path / "out_3d_ov", dead_ends_path=de, strict=True)
    assert s_ov["exit_code"] == 0
    assert s_ov["items"][0]["status"] == "DONE_WALL"
    assert s_ov["items"][0]["fusion_audit_required"] is False


def test_anti_drop_floor_revision_lock_and_state_inheritance(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path)
    (tmp_path / "m.json").write_text("{}", encoding="utf-8")
    cfg = {
        "_config_path": str(tmp_path / "kso.yaml"),
        "_base_dir": str(tmp_path),
        "project": {"name": "demo", "source_paths": ["src/"], "real_data_manifest": str(tmp_path / "m.json")},
        "paths": {"runs_dir": str(tmp_path / "runs")},
        "gates": {"L0_STATIC": {"cmd": "echo ok", "required_for_s3": True}},
        "windows": [
            {
                "tag": "w_antidrop",
                "worktree": str(tmp_path),
                "state_file": str(tmp_path / "runs" / "state_w_antidrop.json"),
                "gpus": ["b200"],
                "targets": [
                    {
                        "id": "moe_fp8",
                        "name": "MoE FP8",
                        "category": "multi_serial",
                        "precision": "fp8",
                        "track": "forward_0ulp",
                        "gpus": ["b200"],
                        "priority": "P0",
                        "e2e_share": 0.3,
                    },
                    {
                        "id": "aux_op",
                        "name": "Aux Op",
                        "category": "single_2d",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "gpus": ["b200"],
                        "priority": "P1",
                        "e2e_share": 0.1,
                    },
                ],
            }
        ],
    }
    wcfg = cfg["windows"][0]
    st = init_window_state(cfg, "w_antidrop", "sess-1", max_active=2)
    de = _mk_dead_ends(tmp_path, "moe_fp8", "b200", prof, fused_proto=False)

    # Round 1 reports t_unfused_us (gap=40%); note precision omitted inside item (must merge tcfg fp8!)
    r1 = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "moe_fp8",
                "flops": 3.5e11,  # 100 us on B200 FP8 practical (3500 TF/s)
                "bytes_fused": 7.0e7,
                "t_unfused_us": 166.6667,  # unfused=60%, gap=40%
                "lat_base_us": 200.0,
                "lat_cur_us": 170.0,
                "profiler_artifact": prof,
            },
            {
                "id": "aux_op",
                "flops": 1.85e11,
                "bytes_fused": 7.0e7,
                "lat_base_us": 120.0,
                "lat_cur_us": 115.0,
                "profiler_artifact": prof,
            },
        ],
    }
    p1 = tmp_path / "r1.json"
    p1.write_text(json.dumps(r1), encoding="utf-8")
    s1 = judge_round(r1, p1, wcfg, tmp_path / "out_r1", state_doc=st, dead_ends_path=de, strict=True)
    st = sync_round_to_state(cfg, "w_antidrop", "sess-1", s1)

    # Round 2 maliciously drops t_unfused_us AND self-reports floor_revision=2 to try wiping history!
    r2_bypass = {
        "gpu": "b200",
        "round": 2,
        "items": [
            {
                "id": "moe_fp8",
                "floor_revision": 2,
                "flops": 3.5e11,
                "bytes_fused": 7.0e7,
                "lat_base_us": 200.0,
                "lat_cur_us": 170.0,
                "vs_base_ci": {"lo": 1.16, "hi": 1.19},
                "vs_prev_ci": {"lo": 0.995, "hi": 1.003},
                "profiler_artifact": prof,
                "judge_signoff_path": _mk_signoff(tmp_path, "moe_fp8", attested=True),
            },
            {
                "id": "aux_op",
                "flops": 1.85e11,
                "bytes_fused": 7.0e7,
                "lat_base_us": 120.0,
                "lat_cur_us": 115.0,
                "profiler_artifact": prof,
            },
        ],
    }
    p2 = tmp_path / "r2.json"
    p2.write_text(json.dumps(r2_bypass), encoding="utf-8")
    s2 = judge_round(r2_bypass, p2, wcfg, tmp_path / "out_r2", state_doc=st, dead_ends_path=de, strict=True)
    it_moe = next(x for x in s2["items"] if x["id"] == "moe_fp8")
    assert it_moe["floor_revision"] == 1  # Locked to durable state!
    assert it_moe["unfused_sol_pct"] == pytest.approx(60.0, rel=1e-2)  # Inherited from R1!
    assert it_moe["fusion_gap_pct"] == pytest.approx(40.0, rel=1e-2)
    assert it_moe["status"] == "OPEN"  # Still blocked by fusion_audit!
    assert any("inherited" in w for w in it_moe.get("accounting_warnings", []))

    # Secondary guard in state.py refuses to LOCK a tampered DONE_WALL summary lacking fusion_audit_verified
    tampered = json.loads(json.dumps(s2))
    for x in tampered["items"]:
        if x["id"] == "moe_fp8":
            x["status"] = "DONE_WALL"
            x["distinct_hypotheses"] = ["h1", "h2"]
            x["fusion_audit_required"] = True
            x["fusion_audit_verified"] = False
    st_guard = sync_round_to_state(cfg, "w_antidrop", "sess-1", tampered)
    assert st_guard["target_matrix"]["moe_fp8::b200"]["status"] == "ACTIVE"

    # Now properly pass fusion_audit -> LOCKED -> next round (aux_op only) inherits unfused_sol_pct & audit status!
    r3_lock = json.loads(json.dumps(r2_bypass))
    r3_lock["round"] = 3
    r3_lock["items"][0]["fusion_audit"] = _valid_audit(prof)
    p3 = tmp_path / "r3.json"
    p3.write_text(json.dumps(r3_lock), encoding="utf-8")
    s3 = judge_round(r3_lock, p3, wcfg, tmp_path / "out_r3", state_doc=st, dead_ends_path=de, strict=True)
    st = sync_round_to_state(cfg, "w_antidrop", "sess-1", s3)
    assert st["target_matrix"]["moe_fp8::b200"]["status"] == "LOCKED"
    assert st["target_matrix"]["moe_fp8::b200"]["fusion_audit_status"] == "verified"

    r4_next = {"gpu": "b200", "round": 4, "items": [r2_bypass["items"][1]]}
    p4 = tmp_path / "r4.json"
    p4.write_text(json.dumps(r4_next), encoding="utf-8")
    s4 = judge_round(r4_next, p4, wcfg, tmp_path / "out_r4", state_doc=st, dead_ends_path=de, strict=True)
    inh_moe = next(x for x in s4["items"] if x["id"] == "moe_fp8")
    assert inh_moe["inherited"] is True
    assert inh_moe["unfused_sol_pct"] == pytest.approx(60.0, rel=1e-2)
    assert inh_moe["fusion_audit_status"] == "verified"


def test_require_unfused_accounting_blocks_missing_unfused_wall(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path)
    wcfg = {
        "tag": "w_req_acct",
        "gpus": ["b200"],
        "e2e_gain_floor_pct": 0.3,
        "require_unfused_accounting": True,
        "targets": [
            {
                "id": "comp_op",
                "name": "Composite Op",
                "category": "onchip_coupled",
                "precision": "bf16",
                "track": "forward_0ulp",
                "gpus": ["b200"],
                "priority": "P0",
                "e2e_share": 0.2,
            }
        ],
    }
    de = _mk_dead_ends(tmp_path, "comp_op", "b200", prof)
    r1 = {
        "gpu": "b200",
        "round": 3,
        "items": [
            {
                "id": "comp_op",
                "flops": 2.0e11,
                "bytes_fused": 5.0e8,
                "lat_base_us": 260.0,
                "lat_cur_us": 200.0,
                "vs_base_ci": {"lo": 1.28, "hi": 1.32},
                "vs_prev_ci": {"lo": 0.995, "hi": 1.003},
                "profiler_artifact": prof,
                "judge_signoff_path": _mk_signoff(tmp_path, "comp_op", attested=True),
            }
        ],
    }
    p1 = tmp_path / "r_req.json"
    p1.write_text(json.dumps(r1), encoding="utf-8")
    s1 = judge_round(r1, p1, wcfg, tmp_path / "out_req", dead_ends_path=de, strict=True)
    assert s1["items"][0]["status"] == "OPEN"
    assert s1["items"][0]["fusion_audit_status"] == "missing_unfused_accounting"

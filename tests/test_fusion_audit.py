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


def test_four_engine_fused_sol_sfu_simt_and_traffic_ratio() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    gb300 = specs["gpus"]["gb300"]

    # Fused VJP/Softmax where HBM is eliminated and SFU (exp/tanh) becomes the bottleneck on B200 (3.60 TOPS prac),
    # while GB300 (7.80 TOPS prac, 2x SFU) shifts bottleneck back to HBM.
    item = {
        "category": "onchip_coupled",
        "precision": "bf16",
        "flops": 1.0e10,          # 5.4 us TC
        "sfu_ops": 7.2e8,         # 200 us SFU on B200 prac (3.6 TOPS); 92.3 us on GB300 prac (7.8 TOPS)
        "bytes_fused": 1.05e9,    # 150 us HBM on both (7.0 TB/s)
        "dram_actual_bytes": 1.155e9,  # 1.10x traffic ratio
        "lat_cur_us": 220.0,
    }
    r_b200 = compute_item_sol(item, b200)
    r_gb300 = compute_item_sol(item, gb300)
    assert r_b200["bottleneck_engine"] == "sfu"
    assert r_b200["sol_practical_pct"] == pytest.approx((200.0 / 220.0) * 100.0, rel=1e-2)
    assert r_b200["dram_traffic_ratio"] == pytest.approx(1.10, rel=1e-3)
    assert r_gb300["bottleneck_engine"] == "hbm"
    assert r_gb300["sol_practical_pct"] == pytest.approx((150.0 / 220.0) * 100.0, rel=1e-2)


def test_sfu_fallback_ratio_and_boost_consistent_floor() -> None:
    from kernel_sol_opt.sol import sfu_tops

    specs = load_gpu_specs()
    # 1. Fallback must be 1/16 (0.0625) of FP32 SIMT, not 0.25 (4x overestimate)
    custom_gpu = {"fp32_simt_tflops": 64.0, "fp32_simt_practical_tflops": 48.0}
    assert sfu_tops(custom_gpu, practical=False) == pytest.approx(4.0, rel=1e-6)
    assert sfu_tops(custom_gpu, practical=True) == pytest.approx(3.0, rel=1e-6)

    # 2. Boost-consistent H100 (4.18) and B200 (4.65) prevent false FLOOR_INVALIDATED on saturated SFU kernels
    h100 = specs["gpus"]["h100_sxm"]
    b200 = specs["gpus"]["b200"]
    assert h100["sfu_tops"] == pytest.approx(4.18, rel=1e-3)
    assert b200["sfu_tops"] == pytest.approx(4.65, rel=1e-3)
    m_h100 = compute_item_sol(
        {"category": "onchip_coupled", "precision": "bf16", "sfu_ops": 4.10e8, "bytes_fused": 1e6, "lat_cur_us": 100.0},
        h100,
    )
    assert m_h100["sol_theo_pct"] < 100.5
    m_b200 = compute_item_sol(
        {"category": "onchip_coupled", "precision": "bf16", "sfu_ops": 4.55e8, "bytes_fused": 1e6, "lat_cur_us": 100.0},
        b200,
    )
    assert m_b200["sol_theo_pct"] < 100.5


def test_subkernels_and_comm3d_include_sfu_and_simt() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]

    # 1. sub_kernels SFU-bound chain (without SFU accounting, t_unfused_us would drop below t_sol_prac!)
    m_sk = compute_item_sol(
        {
            "category": "onchip_coupled",
            "precision": "bf16",
            "sfu_ops": 3.6e8,      # 100 us fused SFU
            "bytes_fused": 7.0e7,  # 10 us fused HBM
            "sub_kernels": [
                {"sfu_ops": 3.6e8, "bytes": 7.0e7},  # 100 us SFU
                {"bytes": 7.0e8},                    # 100 us HBM -> total 200 us -> unfused 50%
            ],
            "lat_cur_us": 0.0,
        },
        b200,
    )
    assert m_sk["t_sol_prac_us"] == pytest.approx(100.0, rel=1e-3)
    assert m_sk["t_unfused_us"] == pytest.approx(200.0, rel=1e-3)
    assert m_sk["unfused_sol_pct"] == pytest.approx(50.0, rel=1e-3)
    assert m_sk["delta_us"] == pytest.approx(100.0, rel=1e-3)

    # 2. comm_3d local time includes sfu_ops and simt_flops
    m_3d = compute_item_sol(
        {
            "category": "comm_3d",
            "precision": "bf16",
            "sfu_ops": 7.2e8,       # 200 us local SFU on B200 prac (3.6 TOPS)
            "bytes_fused": 7.0e7,   # 10 us HBM
            "comm_bytes": 9.0e7,    # 200 us NVLink prac (450 GB/s)
            "lat_cur_us": 250.0,
        },
        b200,
    )
    assert m_3d["t_sol_prac_us"] == pytest.approx(200.0, rel=1e-2)
    assert m_3d["t_unfused_us"] == pytest.approx(400.0, rel=1e-2)
    assert m_3d["unfused_sol_pct"] == pytest.approx(50.0, rel=1e-2)
    assert m_3d["ratio_vs_practical_overlap"] == pytest.approx(1.25, rel=1e-2)


def test_shared_base_reuse_boundary_requires_target_id_and_basis_resets_on_sfu(tmp_path: Path) -> None:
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
                "tag": "w_sfu_reuse",
                "worktree": str(tmp_path),
                "state_file": str(tmp_path / "runs" / "state_w_sfu_reuse.json"),
                "gpus": ["b200"],
                "targets": [
                    {
                        "id": "softcap_vjp",
                        "name": "Softcap VJP",
                        "category": "onchip_coupled",
                        "precision": "bf16",
                        "track": "backward_tol",
                        "gpus": ["b200"],
                        "priority": "P0",
                        "e2e_share": 0.25,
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
    st = init_window_state(cfg, "w_sfu_reuse", "sess-1", max_active=2)
    de = _mk_dead_ends(tmp_path, "softcap_vjp", "b200", prof)

    # Round 1 without sfu_ops -> HBM-bound
    r1 = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "softcap_vjp",
                "flops": 1.0e9,
                "bytes_fused": 7.0e8,
                "t_unfused_us": 200.0,
                "lat_base_us": 220.0,
                "lat_cur_us": 195.0,
                "dram_actual_bytes": 9.1e8,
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
    s1 = judge_round(r1, p1, wcfg, tmp_path / "out1", state_doc=st, dead_ends_path=de, strict=True)
    st = sync_round_to_state(cfg, "w_sfu_reuse", "sess-1", s1)
    sig1 = st["target_matrix"]["softcap_vjp::b200"]["metric_basis_sig"]

    # Round 2 adds sfu_ops + tries shared_base_reuse_boundary WITHOUT shared_base_target_id -> blocked!
    fa_no_ref = _valid_audit(prof, reason_code="shared_base_reuse_boundary")
    r2 = json.loads(json.dumps(r1))
    r2["round"] = 2
    r2["items"][0].update(
        {
            "sfu_ops": 5.4e8,  # 150 us SFU > 100 us HBM -> shifts bottleneck to sfu & changes metric_basis_sig!
            "t_unfused_us": 260.0,
            "lat_cur_us": 255.0,
            "vs_base_ci": {"lo": 1.01, "hi": 1.03},
            "vs_prev_ci": {"lo": 0.995, "hi": 1.004},
            "judge_signoff_path": _mk_signoff(tmp_path, "softcap_vjp", attested=True),
            "fusion_audit": fa_no_ref,
        }
    )
    p2 = tmp_path / "r2.json"
    p2.write_text(json.dumps(r2), encoding="utf-8")
    s2 = judge_round(r2, p2, wcfg, tmp_path / "out2", state_doc=st, dead_ends_path=de, strict=True)
    it2 = next(x for x in s2["items"] if x["id"] == "softcap_vjp")
    assert it2["metric_basis_sig"] != sig1  # SFU addition forces basis_changed!
    assert it2["bottleneck_engine"] == "sfu"
    assert it2["status"] == "OPEN"
    assert "shared_base_target_id" in it2["reason"]

    # Round 3 supplies shared_base_target_id -> DONE_WALL + persisted & inherited bottleneck_engine + dram_traffic_ratio
    r3 = json.loads(json.dumps(r2))
    r3["round"] = 3
    r3["items"][0]["fusion_audit"]["shared_base_target_id"] = "aux_op"
    p3 = tmp_path / "r3.json"
    p3.write_text(json.dumps(r3), encoding="utf-8")
    s3 = judge_round(r3, p3, wcfg, tmp_path / "out3", state_doc=st, dead_ends_path=de, strict=True)
    st = sync_round_to_state(cfg, "w_sfu_reuse", "sess-1", s3)
    assert st["target_matrix"]["softcap_vjp::b200"]["status"] == "LOCKED"
    assert st["target_matrix"]["softcap_vjp::b200"]["bottleneck_engine"] == "sfu"
    assert st["target_matrix"]["softcap_vjp::b200"]["dram_traffic_ratio"] == pytest.approx(1.30, rel=1e-3)
    svg3 = Path(s3["artifacts"]["svg"]).read_text(encoding="utf-8")
    html3 = Path(s3["artifacts"]["html"]).read_text(encoding="utf-8")
    assert "[sfu]" in svg3
    assert "[sfu]" in html3
    assert "traffic 1.30x" in html3

    # Next round inherits bottleneck_engine & dram_traffic_ratio on LOCKED target
    r4 = {"gpu": "b200", "round": 4, "items": [r1["items"][1]]}
    p4 = tmp_path / "r4.json"
    p4.write_text(json.dumps(r4), encoding="utf-8")
    s4 = judge_round(r4, p4, wcfg, tmp_path / "out4", state_doc=st, dead_ends_path=de, strict=True)
    inh = next(x for x in s4["items"] if x["id"] == "softcap_vjp")
    assert inh["inherited"] is True
    assert inh["bottleneck_engine"] == "sfu"
    assert inh["dram_traffic_ratio"] == pytest.approx(1.30, rel=1e-3)


def test_rank_fusion_candidates_exact_four_engine_delta() -> None:
    specs = load_gpu_specs()
    spec = {
        "op": "new_model_layer",
        "gpu": "b200",
        "category": "multi_serial",
        "precision": "bf16",
        "layer_us": 2000.0,
        "e2e_gain_floor_pct": 0.3,
        "top_k": 2,
        "buckets": [],
        "candidates": [
            {
                # HBM-bound high-gap chain -> fuse_r1_direct, saves 100 us (5% of layer)
                "id": "head_vjp_chain",
                "flops": 1.0e9,
                "bytes_fused": 7.0e8,  # 100 us
                "sub_kernels": [{"bytes": 7.0e8}, {"bytes": 7.0e8}],  # 200 us -> delta 100 us
            },
            {
                # Compute-bound TC chain where intermediate HBM is completely hidden or no extra bytes -> exempt!
                "id": "compute_bound_gemm",
                "flops": 3.7e12,       # 2000 us TC
                "bytes_fused": 7.0e7,  # 10 us HBM
                "sub_kernels": [{"flops": 3.7e12, "bytes": 7.0e7}],  # delta == 0
            },
            {
                # Shared base already exists -> reuse_shared (not duplicated!)
                "id": "res_rmsnorm",
                "shared_base_exists": True,
                "shared_base_target_id": "common_res_rmsnorm",
                "bytes_fused": 7.0e8,
                "sub_kernels": [{"bytes": 7.0e8}, {"bytes": 7.0e8}],
            },
            {
                # Hard legality veto -> vetoed
                "id": "allreduce_gemm_cut",
                "veto_code": "global_cross_cta_barrier",
                "bytes_fused": 7.0e8,
                "sub_kernels": [{"bytes": 7.0e8}, {"bytes": 7.0e8}],
            },
            {
                # Compute-bound chain with extra HBM epilogue -> stabilize_main_engine_then_epilogue, saves 40 us (2%)
                "id": "moe_epilogue_chain",
                "flops": 3.7e11,       # 200 us TC
                "bytes_fused": 7.0e7,  # 10 us HBM
                "bytes_unfused": 3.5e8,  # +280 MB = +40 us -> gap=16.7%, delta=40 us
            },
        ],
    }
    res = evaluate_spec(spec, specs)
    cr = res["candidate_ranking"]
    assert cr["selected_candidates"] == ["head_vjp_chain", "moe_epilogue_chain"]
    by_name = {r["name"]: r for r in cr["ranked"]}
    assert by_name["head_vjp_chain"]["decision"] == "fuse_candidate"
    assert by_name["head_vjp_chain"]["r1_strategy"] == "fuse_r1_direct"
    assert by_name["head_vjp_chain"]["delta_us"] == pytest.approx(100.0, rel=1e-2)
    assert by_name["head_vjp_chain"]["e2e_gain_ub_pct"] == pytest.approx(5.0, rel=1e-2)
    assert by_name["moe_epilogue_chain"]["decision"] == "fuse_candidate"
    assert by_name["moe_epilogue_chain"]["r1_strategy"] == "stabilize_main_engine_then_epilogue"
    assert by_name["moe_epilogue_chain"]["delta_us"] == pytest.approx(40.0, rel=1e-2)
    assert by_name["compute_bound_gemm"]["decision"] == "exempt"
    assert by_name["res_rmsnorm"]["decision"] == "reuse_shared"
    assert by_name["allreduce_gemm_cut"]["decision"] == "vetoed"


def test_round1_judge_p0_hardening_suite(tmp_path: Path) -> None:
    from kernel_sol_opt.state import check_stop, select_next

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
                "tag": "w2d",
                "worktree": str(tmp_path),
                "state_file": str(tmp_path / "runs" / "state_w2d.json"),
                "gpus": ["b200", "h100_sxm"],
                "require_unfused_accounting": True,
                "targets": [
                    {
                        "id": "gemm_big",
                        "name": "Big GEMM",
                        "category": "multi_serial",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "small_m_latency": True,  # Even if flagged, compute-bound must NOT drop to 86.96%!
                        "gpus": ["b200", "h100_sxm"],
                        "priority": "P0",
                        "e2e_share": 0.3,
                        "budget_accept_rounds": 4,
                    },
                    {
                        "id": "small_quant",
                        "name": "Small Quant Ref",
                        "category": "single_2d",
                        "base_class": "small_ref",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "gpus": ["b200"],
                        "priority": "P2",
                        "e2e_share": 0.01,
                    },
                ],
            },
            {
                "tag": "w3d",
                "worktree": str(tmp_path),
                "state_file": str(tmp_path / "runs" / "state_w3d.json"),
                "gpus": ["b200"],
                "depends_windows": ["w2d"],
                "targets": [
                    {
                        "id": "ep_comm",
                        "name": "EP Comm",
                        "category": "comm_3d",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "gpus": ["b200"],
                        "priority": "P0",
                        "e2e_share": 0.3,
                    }
                ],
            },
        ],
    }
    w2d = cfg["windows"][0]
    st2d = init_window_state(cfg, "w2d", "s1", max_active=2)
    # 1. small_ref initialized as LOCKED and never promoted to ACTIVE; GPU-balanced promotion covers both GPUs
    assert st2d["target_matrix"]["small_quant::b200"]["status"] == "LOCKED"
    nxt = select_next(cfg, "w2d", session_id="s1", max_active=2)
    assert set(nxt["active_targets"]) == {"gemm_big::b200", "gemm_big::h100_sxm"}

    # 2. Client rN.json cannot override physical_sol_practical_pct, priority, or self-declare blocked_external with ledger!
    # Also small_m_latency on TC-bound kernel (89% SOL) must NOT pass via 86.96% floor!
    r1 = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "gemm_big",
                "physical_sol_practical_pct": 50.0,  # Tamper attempt!
                "priority": "P2",                    # Tamper attempt!
                "blocked_external": True,            # Tamper attempt with ledger!
                "blocker_evidence": "Fake client self-declared external blocker string.",
                "flops": 1.85e12,                    # 1000 us TC on B200 prac (1850 TF/s)
                "bytes_fused": 7.0e7,                # 10 us HBM
                "lat_base_us": 1200.0,
                "lat_cur_us": 1120.0,                # 89.29% practical SOL (would pass 86.96% bug, must fail 92%!)
                "profiler_artifact": prof,
            }
        ],
    }
    p1 = tmp_path / "r1_tamper.json"
    p1.write_text(json.dumps(r1), encoding="utf-8")
    s1 = judge_round(r1, p1, w2d, tmp_path / "out_t1", state_doc=st2d, strict=True)
    it1 = next(x for x in s1["items"] if x["id"] == "gemm_big")
    assert it1["status"] == "OPEN"  # Not BLOCKED_EXTERNAL, not DONE_SOL (89.3% < 92%)!
    assert it1["priority"] == "P0"  # Contract priority preserved!

    # 3. Multi-bucket regression blocks DONE_SOL even if aggregate looks fast!
    r2_bkt = {
        "gpu": "b200",
        "round": 2,
        "items": [
            {
                "id": "gemm_big",
                "flops": 1.85e12,
                "bytes_fused": 7.0e7,
                "lat_base_us": 1200.0,
                "lat_cur_us": 1020.0,  # 98% aggregate
                "buckets": [
                    {"name": "prefill_32k", "flops": 1.85e12, "bytes_fused": 7.0e7, "lat_cur_us": 1020.0, "vs_base_ci": {"lo": 1.15, "hi": 1.20}},
                    {"name": "decode_b1", "flops": 1.85e10, "bytes_fused": 7.0e7, "lat_cur_us": 12.0, "vs_base_ci": {"lo": 0.90, "hi": 0.95}},
                ],
                "profiler_artifact": prof,
            }
        ],
    }
    p2 = tmp_path / "r2_bkt.json"
    p2.write_text(json.dumps(r2_bkt), encoding="utf-8")
    s2 = judge_round(r2_bkt, p2, w2d, tmp_path / "out_t2", state_doc=st2d, strict=True)
    assert next(x for x in s2["items"] if x["id"] == "gemm_big")["status"] == "REGRESSION"

    # 4. Multi-GPU window: clearing b200 while h100_sxm still ACTIVE returns GPU_CLEARED_WINDOW_OPEN (exit_code=2)!
    r3_b200_ok = {
        "gpu": "b200",
        "round": 3,
        "items": [
            {
                "id": "gemm_big",
                "flops": 1.85e12,
                "bytes_fused": 7.0e7,
                "lat_base_us": 1200.0,
                "lat_cur_us": 1050.0,  # 95.2% >= 92%
                "profiler_artifact": prof,
            }
        ],
    }
    p3 = tmp_path / "r3_b200.json"
    p3.write_text(json.dumps(r3_b200_ok), encoding="utf-8")
    s3 = judge_round(r3_b200_ok, p3, w2d, tmp_path / "out_t3", state_doc=st2d, strict=True)
    assert s3["verdict"] == "GPU_CLEARED_WINDOW_OPEN"
    assert s3["exit_code"] == 2

    # 5. depends_windows barrier blocks w3d check_stop while w2d is not s2_cleared!
    init_window_state(cfg, "w3d", "s3d", max_active=1)
    cs3d = check_stop(cfg, "w3d")
    assert cs3d["allow_gpu_release"] is False
    assert any(b["window"] == "w2d" for b in cs3d["blocking_windows"])

    # 6. L2 resident warning + hybrid nvlink_bytes/ib_bytes on comm_3d
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    m_l2 = compute_item_sol(
        {"category": "multi_serial", "precision": "bf16", "bytes_fused": 4.0e7, "bytes_unfused": 8.0e7, "lat_cur_us": 0.0},
        b200,
    )
    assert m_l2["l2_resident_warning"] is not None
    m_hyb = compute_item_sol(
        {
            "category": "comm_3d",
            "comm_topology": "hierarchical",
            "nvlink_bytes": 4.5e7,  # 100 us at 450 GB/s
            "ib_bytes": 3.6e6,      # 100 us at 36 GB/s -> hierarchical total = 200 us
            "t_local_us": 200.0,
            "lat_cur_us": 220.0,
        },
        b200,
    )
    assert m_hyb["t_sol_prac_us"] == pytest.approx(200.0, rel=1e-2)
    assert m_hyb["t_unfused_us"] == pytest.approx(400.0, rel=1e-2)


def test_round2_p1_fixes_contract_strip_small_ref_depends_hash_and_bucket_isolation(tmp_path: Path) -> None:
    from kernel_sol_opt.config import compute_contract_sha256
    from kernel_sol_opt.state import check_stop, load_state, state_path_for_window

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
                "tag": "w2d",
                "worktree": str(tmp_path),
                "state_file": str(tmp_path / "runs" / "state_w2d.json"),
                "gpus": ["b200"],
                "targets": [
                    {
                        "id": "moe_big",
                        "name": "MoE Big",
                        "category": "multi_serial",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        # NOTE: small_m_latency intentionally OMITTED from tcfg!
                        "gpus": ["b200"],
                        "priority": "P0",
                        "e2e_share": 0.3,
                    },
                    {
                        "id": "small_q",
                        "name": "Small Quant",
                        "category": "single_2d",
                        "base_class": "small_ref",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "gpus": ["b200"],
                        "priority": "P2",
                        "e2e_share": 0.01,
                    },
                ],
            },
            {
                "tag": "w3d",
                "worktree": str(tmp_path),
                "state_file": str(tmp_path / "runs" / "state_w3d.json"),
                "gpus": ["b200"],
                "depends_windows": ["w2d"],
                "targets": [
                    {
                        "id": "ep_c",
                        "name": "EP C",
                        "category": "comm_3d",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "gpus": ["b200"],
                        "priority": "P0",
                        "e2e_share": 0.3,
                    }
                ],
            },
        ],
    }
    st2d = init_window_state(cfg, "w2d", "s1", max_active=2)

    # P1-1: Omitted default key `small_m_latency` MUST be stripped from rN.json (cannot inject true + fake 5000us floor!)
    r_inj = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "moe_big",
                "small_m_latency": True,
                "small_m_floor_us": 5000.0,
                "flops": 1.85e12,
                "bytes_fused": 7.0e7,
                "lat_base_us": 6000.0,
                "lat_cur_us": 5500.0,
                "profiler_artifact": prof,
            }
        ],
    }
    p_inj = tmp_path / "r_inj.json"
    p_inj.write_text(json.dumps(r_inj), encoding="utf-8")
    s_inj = judge_round(r_inj, p_inj, cfg["windows"][0], tmp_path / "out_inj", state_doc=st2d, strict=True)
    assert next(x for x in s_inj["items"] if x["id"] == "moe_big")["status"] == "OPEN"

    # P1-2: Submitting a small_ref target to S2 returns exit_code=3 (REJECT_SMALL_REF_IN_S2) without mutating state
    r_sref = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {"id": "moe_big", "flops": 1.85e12, "bytes_fused": 7.0e7, "lat_base_us": 1200.0, "lat_cur_us": 1150.0, "profiler_artifact": prof},
            {"id": "small_q", "flops": 1.0e9, "bytes_fused": 1.0e7, "lat_base_us": 10.0, "lat_cur_us": 10.0, "profiler_artifact": prof},
        ],
    }
    p_sr = tmp_path / "r_sr.json"
    p_sr.write_text(json.dumps(r_sref), encoding="utf-8")
    s_sr = judge_round(r_sref, p_sr, cfg["windows"][0], tmp_path / "out_sr", state_doc=st2d, strict=True)
    assert s_sr["exit_code"] == 3
    assert s_sr["verdict"] == "REJECT_SMALL_REF_IN_S2"

    # P1-3: depends_windows is locked in contract_sha256 (deleting it changes hash!) & check_stop persists allow_gpu_release=False
    h_with_dep = compute_contract_sha256(cfg, "w3d")
    cfg_no_dep = json.loads(json.dumps(cfg))
    cfg_no_dep["windows"][1].pop("depends_windows")
    assert compute_contract_sha256(cfg_no_dep, "w3d") != h_with_dep
    init_window_state(cfg, "w3d", "s3d", max_active=1)
    cs3 = check_stop(cfg, "w3d")
    assert cs3["allow_gpu_release"] is False
    assert load_state(state_path_for_window(cfg, "w3d"))["allow_gpu_release"] is False

    # P1-4: Bucket without CI detects latency regression AND does NOT inherit parent aggregate small_m_floor_us
    r_bkt = {
        "gpu": "b200",
        "round": 2,
        "items": [
            {
                "id": "moe_big",
                "small_m_floor_us": 5000.0,
                "flops": 1.85e12,
                "bytes_fused": 7.0e7,
                "lat_base_us": 1200.0,
                "lat_cur_us": 1020.0,
                "buckets": [
                    {"name": "decode_b1", "flops": 1.0e9, "bytes_fused": 7.0e7, "lat_base_us": 10.0, "lat_cur_us": 12.0},
                ],
                "profiler_artifact": prof,
            }
        ],
    }
    p_bkt = tmp_path / "r_bkt2.json"
    p_bkt.write_text(json.dumps(r_bkt), encoding="utf-8")
    s_bkt = judge_round(r_bkt, p_bkt, cfg["windows"][0], tmp_path / "out_bkt2", state_doc=st2d, strict=True)
    assert next(x for x in s_bkt["items"] if x["id"] == "moe_big")["status"] == "REGRESSION"





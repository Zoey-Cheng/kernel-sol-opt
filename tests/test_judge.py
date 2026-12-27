"""Tests for fail-closed judge.py (F2, F3, F5, B2, B4, R2-1, R2-2)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernel_sol_opt.gate import sha256_file
from kernel_sol_opt.judge import judge_round


def _mk_prof(tmp_path: Path, name: str = "ncu_r1.rep") -> dict:
    p = tmp_path / name
    p.write_text("ncu hardware counters: dram=84% tc=88%", encoding="utf-8")
    return {"tool": "ncu", "path": str(p), "sha256": sha256_file(p)}


def _mk_judge_signoff(tmp_path: Path, tid: str) -> str:
    p = tmp_path / f"signoff_{tid}.json"
    p.write_text(json.dumps({"target_id": tid, "signed": True, "verdict": "DONE_WALL"}), encoding="utf-8")
    return str(p)


def test_fail_closed_defaults_and_sota_floor_b2(tmp_path: Path) -> None:
    wcfg = {
        "tag": "w2d",
        "gpus": ["h100_sxm"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "gemm_fp8",
                "name": "GEMM FP8",
                "category": "single_2d",
                "op_subtype": "tc_gemm_fp8",
                "precision": "fp8",
                "track": "forward_0ulp",
                "gpus": ["h100_sxm"],
                "priority": "P0",
                "e2e_share": 0.3,
                "sota_required": True,
            }
        ],
    }
    # High SOL (>=92% practical) but missing profiler_artifact -> PROFILE_DEEP_DIVE (fail-closed!)
    r1 = {
        "gpu": "h100_sxm",
        "round": 1,
        "items": [
            {
                "id": "gemm_fp8",
                "flops": 1.7776e11,
                "bytes_fused": 1e7,
                "lat_base_us": 130.0,
                "lat_cur_us": 102.0,
                "vs_base_ci": {"lo": 1.25, "hi": 1.30},
                "vs_prev_ci": {"lo": 1.25, "hi": 1.30},
                "ratio_vs_oss_sota": 1.02,
                "profiler_evidence": "ncu long enough string without file",
            }
        ],
    }
    p1 = tmp_path / "r1.json"
    p1.write_text(json.dumps(r1), encoding="utf-8")
    s1 = judge_round(r1, p1, wcfg, tmp_path / "out1", strict=True)
    assert s1["exit_code"] == 2
    assert s1["items"][0]["status"] == "PROFILE_DEEP_DIVE"

    # Add real profiler artifact, but slower than SOTA (>1.05x) -> OPEN (not DONE_SOL!)
    r1["items"][0]["profiler_artifact"] = _mk_prof(tmp_path)
    r1["items"][0]["ratio_vs_oss_sota"] = 1.12
    s2 = judge_round(r1, p1, wcfg, tmp_path / "out2", strict=True)
    assert s2["items"][0]["status"] == "OPEN"

    # Beat SOTA + real profiler -> DONE_SOL (EXIT=0) + R0 rescaled to practical axis (F5)
    r1["items"][0]["ratio_vs_oss_sota"] = 0.98
    s3 = judge_round(r1, p1, wcfg, tmp_path / "out3", strict=True)
    assert s3["exit_code"] == 0
    assert s3["items"][0]["status"] == "DONE_SOL"
    assert s3["items"][0]["trajectory"][0]["sol_practical_pct"] > 70.0


def test_split_ci_regression_and_dead_ends_done_wall_r2_1(tmp_path: Path) -> None:
    wcfg = {
        "tag": "w2d",
        "gpus": ["h100_sxm"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "moe_fused",
                "name": "MoE Fused",
                "category": "multi_serial",
                "precision": "bf16",
                "track": "forward_0ulp",
                "gpus": ["h100_sxm"],
                "priority": "P0",
                "e2e_share": 0.3,
            }
        ],
    }
    prof = _mk_prof(tmp_path)
    # Silent regression from 1.50x back to 1.20x: vs_base_ci > 1.0, but vs_prev_ci.hi < 0.99 -> REGRESSION!
    r_reg = {
        "gpu": "h100_sxm",
        "round": 2,
        "items": [
            {
                "id": "moe_fused",
                "flops": 4e10,
                "bytes_fused": 5e7,
                "lat_base_us": 150.0,
                "lat_cur_us": 125.0,
                "vs_base_ci": {"lo": 1.18, "hi": 1.22},
                "vs_prev_ci": {"lo": 0.78, "hi": 0.82},
                "hypothesis_id": "h_bad",
                "profiler_artifact": prof,
            }
        ],
    }
    p_reg = tmp_path / "r_reg.json"
    p_reg.write_text(json.dumps(r_reg), encoding="utf-8")
    s_reg = judge_round(r_reg, p_reg, wcfg, tmp_path / "out_reg", strict=True)
    assert s_reg["items"][0]["status"] == "REGRESSION"

    # Verified dead_ends.jsonl with 2 distinct hypotheses + Judge signoff -> DONE_WALL even when vs_base_ci=1.50x!
    de = tmp_path / "dead_ends.jsonl"
    de.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "target_id": "moe_fused",
                        "gpu": "h100_sxm",
                        "floor_revision": 1,
                        "hypothesis_id": "h_splitk",
                        "vs_prev_ci": {"lo": 0.995, "hi": 1.008},
                        "profiler_artifact": prof,
                    }
                ),
                json.dumps(
                    {
                        "target_id": "moe_fused",
                        "gpu": "h100_sxm",
                        "floor_revision": 1,
                        "hypothesis_id": "h_warpspec",
                        "vs_prev_ci": {"lo": 0.992, "hi": 1.005},
                        "profiler_artifact": prof,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r_wall = {
        "gpu": "h100_sxm",
        "round": 3,
        "items": [
            {
                "id": "moe_fused",
                "flops": 4e10,
                "bytes_fused": 5e7,
                "lat_base_us": 150.0,
                "lat_cur_us": 100.0,
                "vs_base_ci": {"lo": 1.48, "hi": 1.52},
                "vs_prev_ci": {"lo": 0.995, "hi": 1.005},
                "profiler_artifact": prof,
                "judge_signoff_path": _mk_judge_signoff(tmp_path, "moe_fused"),
            }
        ],
    }
    p_wall = tmp_path / "r_wall.json"
    p_wall.write_text(json.dumps(r_wall), encoding="utf-8")
    s_wall = judge_round(r_wall, p_wall, wcfg, tmp_path / "out_wall", dead_ends_path=de, strict=True)
    assert s_wall["exit_code"] == 0
    assert s_wall["items"][0]["status"] == "DONE_WALL"
    assert len(s_wall["items"][0]["distinct_hypotheses"]) == 2


def test_per_item_floor_revision_and_3d_b200_no_false_floor_b4_r2_2(tmp_path: Path) -> None:
    wcfg = {
        "tag": "w3d",
        "gpus": ["b200"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "ep_comm",
                "name": "EP8 B200",
                "category": "comm_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "gpus": ["b200"],
                "comm_mode": "ce_sharp",
                "priority": "P0",
                "e2e_share": 0.3,
            },
            {
                "id": "tp_comm",
                "name": "TP8 B200",
                "category": "comm_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "gpus": ["b200"],
                "comm_mode": "ce_sharp",
                "priority": "P1",
                "e2e_share": 0.2,
            },
        ],
    }
    prof = _mk_prof(tmp_path, "nsys_r1.sqlite")
    prof["tool"] = "nsys"
    # ep_comm achieves 600 GB/s on B200 (ratio_prac=0.75 <= 1.03, ratio_theo=1.50 > 0.995) -> DONE_SOL (NOT FLOOR_INVALIDATED!)
    # tp_comm claims impossible 1200 GB/s (>900 GB/s theoretical) -> FLOOR_INVALIDATED (EXIT=4)
    r1 = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "ep_comm",
                "comm_link": "nvlink",
                "comm_bytes": 90e6,
                "t_local_us": 100.0,
                "t_local_theo_us": 80.0,
                "lat_base_us": 260.0,
                "lat_cur_us": 150.0,
                "profiler_artifact": prof,
            },
            {
                "id": "tp_comm",
                "comm_link": "nvlink",
                "comm_bytes": 90e6,
                "t_local_us": 50.0,
                "t_local_theo_us": 40.0,
                "lat_base_us": 120.0,
                "lat_cur_us": 75.0,
                "profiler_artifact": prof,
            },
        ],
    }
    p1 = tmp_path / "r1.json"
    p1.write_text(json.dumps(r1), encoding="utf-8")
    s1 = judge_round(r1, p1, wcfg, tmp_path / "out", strict=True)
    by_id = {x["id"]: x for x in s1["items"]}
    assert by_id["ep_comm"]["status"] == "DONE_SOL"
    assert by_id["tp_comm"]["status"] == "FLOOR_INVALIDATED"
    assert s1["exit_code"] == 4


def test_auto_derive_ai_tf_high_ai_svg_3d_truncation_and_gpu_validation(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path, "ncu_high_ai.ncu-rep")
    wcfg_2d = {
        "tag": "w2d_ai",
        "gpus": ["b200"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "fp8_moe_32k",
                "name": "FP8 MoE 32K + Per-Rank EP4/EP8 Shapes",
                "category": "multi_serial",
                "precision": "fp8",
                "track": "forward_0ulp",
                "gpus": ["b200"],
                "priority": "P0",
                "e2e_share": 0.25,
            }
        ],
    }
    # Missing top-level gpu but single item carries gpu -> inferred cleanly; raw flops/bytes -> auto ai & tf
    r1 = {
        "round": 1,
        "items": [
            {
                "id": "fp8_moe_32k",
                "gpu": "b200",
                "flops": 3.6154e12,
                "bytes_fused": 1.0e9,
                "lat_base_us": 2200.0,
                "lat_cur_us": 2000.0,
                "profiler_artifact": prof,
            }
        ],
    }
    p1 = tmp_path / "r1.json"
    p1.write_text(json.dumps(r1), encoding="utf-8")
    s1 = judge_round(r1, p1, wcfg_2d, tmp_path / "out_2d", strict=True)
    it0 = s1["items"][0]
    assert it0["ai"] == pytest.approx(3615.4, rel=1e-3)
    assert it0["tf"] == pytest.approx(1807.7, rel=1e-3)
    assert it0["trajectory"][0]["ai"] == pytest.approx(3615.4, rel=1e-3)
    svg_2d = Path(s1["artifacts"]["svg"]).read_text(encoding="utf-8")
    assert ">10000</text>" in svg_2d
    assert 'text-anchor="end"' in svg_2d
    assert 'fill-opacity="0.92"' in svg_2d

    # Multi-GPU JSON without top-level gpu -> clear ValueError (never raw KeyError)
    r_multi = {"round": 1, "items": [{"id": "a", "gpu": "h100_sxm"}, {"id": "b", "gpu": "h20"}]}
    with pytest.raises(ValueError, match="multiple GPUs"):
        judge_round(r_multi, p1, wcfg_2d, tmp_path / "out_err", strict=True)

    # 3D long name truncation with ellipsis
    wcfg_3d = {
        "tag": "w3d_trunc",
        "gpus": ["h100_sxm"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "ep_long",
                "name": "8xH100/8xH20 EP=8 FP8 MoE Fwd Overlap Very Long Name",
                "category": "comm_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "gpus": ["h100_sxm"],
                "comm_mode": "ce_sharp",
                "priority": "P0",
                "e2e_share": 0.3,
            }
        ],
    }
    prof3 = _mk_prof(tmp_path, "nsys_trunc.sqlite")
    prof3["tool"] = "nsys"
    r3 = {
        "gpu": "h100_sxm",
        "round": 1,
        "items": [
            {
                "id": "ep_long",
                "comm_link": "nvlink",
                "comm_bytes": 64e6,
                "t_local_us": 200.0,
                "t_local_theo_us": 180.0,
                "lat_base_us": 300.0,
                "lat_cur_us": 260.0,
                "profiler_artifact": prof3,
            }
        ],
    }
    p3 = tmp_path / "r3.json"
    p3.write_text(json.dumps(r3), encoding="utf-8")
    s3 = judge_round(r3, p3, wcfg_3d, tmp_path / "out_3d", strict=True)
    svg_3d = Path(s3["artifacts"]["svg"]).read_text(encoding="utf-8")
    assert "8xH100/8xH20 EP=8 FP8 MoE Fwd Ove..." in svg_3d
    assert 'x="264.0"' in svg_3d


def test_live_speedup_never_false_stalled_by_prior_dead_ends_and_skipped_diag(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path, "ncu_r7.rep")
    wcfg = {
        "tag": "w2d_stall",
        "gpus": ["gb300"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "sparse_mla",
                "name": "Sparse MLA",
                "category": "onchip_coupled",
                "precision": "bf16",
                "track": "forward_0ulp",
                "gpus": ["gb300"],
                "priority": "P0",
                "e2e_share": 0.16,  # wall_delta = max(1.5, 0.3/0.16) = 1.875%
            }
        ],
    }
    de = tmp_path / "dead_ends.jsonl"
    de.write_text(
        "\n".join(
            [
                json.dumps({"target_id": "sparse_mla", "gpu": "gb300", "floor_revision": 1, "round": 5, "hypothesis_id": "h_old1", "vs_prev_ci": {"lo": 0.99, "hi": 1.005}, "profiler_artifact": prof}),
                json.dumps({"target_id": "sparse_mla", "gpu": "gb300", "floor_revision": 1, "round": 6, "hypothesis_id": "h_old2", "vs_prev_ci": {"lo": 0.99, "hi": 1.004}, "profiler_artifact": prof}),
                json.dumps({"target_id": "sparse_mla", "gpu": "gb300", "floor_revision": 1, "round": 6, "hypothesis_id": "h_bad_tool", "vs_prev_ci": {"lo": 0.99, "hi": 1.004}, "profiler_artifact": {"tool": "abba", "path": str(tmp_path / "ncu_r7.rep")}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # R7 itself delivers +2.166% (> 1.875% wall_delta) -> MUST NOT trigger DONE_WALL even with judge signoff!
    r7 = {
        "gpu": "gb300",
        "round": 7,
        "items": [
            {
                "id": "sparse_mla",
                "flops": 2e11,
                "bytes_fused": 5e8,
                "lat_base_us": 260.0,
                "lat_cur_us": 240.0,
                "vs_base_ci": {"lo": 1.07, "hi": 1.09},
                "vs_prev_ci": {"lo": 1.015, "hi": 1.02166},
                "hypothesis_id": "h_r7_win",
                "profiler_artifact": prof,
                "judge_signoff_path": _mk_judge_signoff(tmp_path, "sparse_mla"),
            }
        ],
    }
    p7 = tmp_path / "r7.json"
    p7.write_text(json.dumps(r7), encoding="utf-8")
    s7 = judge_round(r7, p7, wcfg, tmp_path / "out_r7", dead_ends_path=de, strict=True)
    it7 = s7["items"][0]
    assert it7["status"] == "OPEN"
    assert s7["exit_code"] == 2
    assert it7["distinct_hypotheses"] == []
    assert any(x["hypothesis_id"] == "h_bad_tool" for x in it7.get("dead_ends_skipped", []))


def test_small_m_multi_launch_and_explicit_floor(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path, "ncu_sm.rep")
    wcfg = {
        "tag": "w2d_sm",
        "gpus": ["b200"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "narrow_lin",
                "name": "Narrow TP Linear Suite",
                "category": "single_2d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "gpus": ["b200"],
                "small_m_latency": True,
                "priority": "P0",
                "e2e_share": 0.16,
            }
        ],
    }
    # 153-shape aggregate latency with explicit small_m_floor_us -> DONE_SOL when within 1.15x floor & beats SOTA
    r1 = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "narrow_lin",
                "num_launches": 153,
                "small_m_floor_us": 2200.0,
                "flops": 2.0e12,
                "bytes_fused": 4.0e9,
                "lat_base_us": 2600.0,
                "lat_cur_us": 2411.0,
                "ratio_vs_oss_sota": 0.94,
                "profiler_artifact": prof,
            }
        ],
    }
    p1 = tmp_path / "r1_sm.json"
    p1.write_text(json.dumps(r1), encoding="utf-8")
    s1 = judge_round(r1, p1, wcfg, tmp_path / "out_sm", strict=True)
    assert s1["exit_code"] == 0
    assert s1["items"][0]["status"] == "DONE_SOL"
    assert "2200.0 us" in s1["items"][0]["reason"]


def test_post_win_dead_ends_unblocked_on_signoff_replay_round(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path, "nsys_r17.sqlite")
    prof["tool"] = "nsys"
    wcfg = {
        "tag": "w3d_replay",
        "gpus": ["h100_sxm"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "ep8_fwd",
                "name": "EP8 FP8 Fwd",
                "category": "comm_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "comm_mode": "ce_sharp",
                "gpus": ["h100_sxm"],
                "priority": "P0",
                "e2e_share": 0.32,
            }
        ],
    }
    # R17 was a noisy winning round (vs_prev_ci.hi = 1.071 -> +7.1%), then R18 & R19 reverted into dead_ends.jsonl
    r17 = {
        "gpu": "h100_sxm",
        "round": 17,
        "items": [
            {
                "id": "ep8_fwd",
                "comm_link": "nvlink",
                "comm_bytes": 64e6,
                "t_local_us": 5000.0,
                "t_local_theo_us": 4500.0,
                "lat_base_us": 6800.0,
                "lat_cur_us": 6520.0,
                "vs_base_ci": {"lo": 1.02, "hi": 1.06},
                "vs_prev_ci": {"lo": 0.987, "hi": 1.071},
                "hypothesis_id": "h_r17_win",
                "profiler_artifact": prof,
            }
        ],
    }
    p17 = tmp_path / "r17.json"
    p17.write_text(json.dumps(r17), encoding="utf-8")

    de = tmp_path / "dead_ends.jsonl"
    de.write_text(
        "\n".join(
            [
                json.dumps({"target_id": "ep8_fwd", "gpu": "h100_sxm", "floor_revision": 1, "round": 18, "hypothesis_id": "h_r18_fail", "vs_prev_ci": {"lo": 0.95, "hi": 1.002}, "profiler_artifact": prof}),
                json.dumps({"target_id": "ep8_fwd", "gpu": "h100_sxm", "floor_revision": 1, "round": 19, "hypothesis_id": "h_r19_fail", "vs_prev_ci": {"lo": 0.96, "hi": 1.004}, "profiler_artifact": prof}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Re-submitting R17's unchanged best point with Judge signoff + post-win dead-ends (R18, R19) -> DONE_WALL!
    r20 = json.loads(json.dumps(r17))
    r20["round"] = 20
    r20["items"][0]["judge_signoff_path"] = _mk_judge_signoff(tmp_path, "ep8_fwd")
    p20 = tmp_path / "r20.json"
    p20.write_text(json.dumps(r20), encoding="utf-8")
    fake_state = {
        "target_matrix": {"ep8_fwd::h100_sxm": {"status": "ACTIVE", "floor_revision": 1}},
        "round_ledger": [{"gpu": "h100_sxm", "round": 17, "input_path": str(p17)}],
    }
    s20 = judge_round(r20, p20, wcfg, tmp_path / "out_r20", state_doc=fake_state, dead_ends_path=de, strict=True)
    assert s20["exit_code"] == 0
    assert s20["items"][0]["status"] == "DONE_WALL"
    assert set(s20["items"][0]["distinct_hypotheses"]) == {"h_r18_fail", "h_r19_fail"}


def test_chronological_stalled_hyps_and_flat_dead_end_fields(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path, "nsys_flat.sqlite")
    prof["tool"] = "nsys"
    wcfg = {
        "tag": "w3d_chrono",
        "gpus": ["gb300"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "ep8_nvl72",
                "name": "EP8 NVL72",
                "category": "comm_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "comm_mode": "ce_sharp",
                "gpus": ["gb300"],
                "priority": "P0",
                "e2e_share": 0.32,
            }
        ],
    }
    # Old undated dead-end with hi=+2.58% + a flat-layout dead-end + new R10 failed attempt in history:
    # R10 & newer flat dead-end must win the tail slice [-2:] instead of being shadowed by old undated hi=+2.58%!
    de = tmp_path / "dead_ends.jsonl"
    de.write_text(
        "\n".join(
            [
                json.dumps({"target_id": "ep8_nvl72", "gpu": "gb300", "floor_revision": 1, "hypothesis_id": "h_old_undated_hi", "vs_prev_ci": {"lo": 0.99, "hi": 1.0258}, "profiler_artifact": prof}),
                json.dumps({"target_id": "ep8_nvl72", "gpu": "gb300", "floor_revision": 1, "round": 10, "hypothesis_id": "h_flat_de", "vs_prev_ci": {"lo": 0.96, "hi": 1.003}, "tool": "nsys", "artifact_path": prof["path"], "artifact_sha256": prof["sha256"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r10 = {
        "gpu": "gb300",
        "round": 10,
        "items": [
            {
                "id": "ep8_nvl72",
                "comm_link": "nvlink",
                "comm_bytes": 64e6,
                "t_local_us": 4500.0,
                "t_local_theo_us": 4000.0,
                "lat_base_us": 5600.0,
                "lat_cur_us": 4900.0,
                "vs_base_ci": {"lo": 1.12, "hi": 1.16},
                "vs_prev_ci": {"lo": 0.99, "hi": 1.0044},
                "hypothesis_id": "h_r10_fail",
                "profiler_artifact": prof,
                "judge_signoff_path": _mk_judge_signoff(tmp_path, "ep8_nvl72"),
            }
        ],
    }
    p10 = tmp_path / "r10.json"
    p10.write_text(json.dumps(r10), encoding="utf-8")
    s10 = judge_round(r10, p10, wcfg, tmp_path / "out_chrono", dead_ends_path=de, strict=True)
    assert s10["exit_code"] == 0
    assert s10["items"][0]["status"] == "DONE_WALL"
    assert set(s10["items"][0]["distinct_hypotheses"]) == {"h_flat_de", "h_r10_fail"}


def test_sota_provenance_validation_and_3d_flops_warning(tmp_path: Path) -> None:
    prof = _mk_prof(tmp_path, "ncu_sota.rep")
    wcfg = {
        "tag": "w2d_sota",
        "gpus": ["gb300"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "gdn_fwd",
                "name": "GDN Fwd",
                "category": "onchip_coupled",
                "precision": "bf16",
                "track": "forward_0ulp",
                "gpus": ["gb300"],
                "priority": "P0",
                "e2e_share": 0.16,
            }
        ],
    }
    # Placeholder / self-baseline SOTA must be rejected even if numeric ratio <= 1.05
    r_bad = {
        "gpu": "gb300",
        "round": 1,
        "items": [
            {
                "id": "gdn_fwd",
                "flops": 2.0e12,
                "bytes_fused": 1.0e9,
                "lat_base_us": 1200.0,
                "lat_cur_us": 1000.0,
                "ratio_vs_oss_sota": 0.90,
                "oss_sota_lib": "placeholder",
                "sota_required": True,
                "profiler_artifact": prof,
            }
        ],
    }
    p_bad = tmp_path / "r_bad.json"
    p_bad.write_text(json.dumps(r_bad), encoding="utf-8")
    s_bad = judge_round(r_bad, p_bad, wcfg, tmp_path / "out_bad", strict=True)
    it_bad = s_bad["items"][0]
    assert it_bad["status"] == "OPEN"
    assert "invalid SOTA provenance" in it_bad["reason"]
    assert it_bad.get("sota_warnings")

    # Non-0-ULP real industry SOTA (e.g., FLA 0.5.2) with explicit lib + lat_us passes cleanly
    r_ok = {
        "gpu": "gb300",
        "round": 2,
        "items": [
            {
                "id": "gdn_fwd",
                "flops": 2.0e12,
                "bytes_fused": 1.0e9,
                "lat_base_us": 1200.0,
                "lat_cur_us": 1000.0,
                "oss_sota": {"lib": "fla-0.5.2", "lat_us": 1750.4, "preserves_0ulp": False},
                "sota_required": True,
                "profiler_artifact": prof,
            }
        ],
    }
    p_ok = tmp_path / "r_ok.json"
    p_ok.write_text(json.dumps(r_ok), encoding="utf-8")
    s_ok = judge_round(r_ok, p_ok, wcfg, tmp_path / "out_ok", strict=True)
    it_ok = s_ok["items"][0]
    assert it_ok["oss_sota_lib"] == "fla-0.5.2"
    assert it_ok["oss_sota_0ulp"] is False
    assert it_ok["ratio_vs_oss_sota"] == pytest.approx(1000.0 / 1750.4, rel=1e-3)
    assert not it_ok.get("sota_warnings")

    # 3D comm_3d with 1000x inflated flops vs t_local_us emits accounting_warnings
    prof3 = _mk_prof(tmp_path, "nsys_scale.sqlite")
    prof3["tool"] = "nsys"
    wcfg3 = {
        "tag": "w3d_scale",
        "gpus": ["gb300"],
        "e2e_gain_floor_pct": 0.3,
        "targets": [
            {
                "id": "ep4",
                "name": "EP4",
                "category": "comm_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "comm_mode": "ce_sharp",
                "gpus": ["gb300"],
                "priority": "P0",
                "e2e_share": 0.2,
            }
        ],
    }
    r3 = {
        "gpu": "gb300",
        "round": 1,
        "items": [
            {
                "id": "ep4",
                "flops": 3.22e15,
                "t_local_us": 2652.8,
                "t_comm_us": 1357.9,
                "lat_base_us": 4180.0,
                "lat_cur_us": 3841.2,
                "profiler_artifact": prof3,
            }
        ],
    }
    p3 = tmp_path / "r3_scale.json"
    p3.write_text(json.dumps(r3), encoding="utf-8")
    s3 = judge_round(r3, p3, wcfg3, tmp_path / "out_3d_scale", strict=True)
    assert s3["items"][0].get("accounting_warnings")


def test_state_resets_best_on_metric_basis_change(tmp_path: Path) -> None:
    from kernel_sol_opt.state import init_window_state, sync_round_to_state

    cfg = {
        "_config_path": str(tmp_path / "kso.yaml"),
        "_config_dir": str(tmp_path),
        "project": {"name": "demo", "source_paths": ["src/"], "real_data_manifest": str(tmp_path / "m.json")},
        "paths": {"runs_dir": str(tmp_path / "runs")},
        "windows": [
            {
                "tag": "w_basis",
                "worktree": str(tmp_path),
                "state_file": str(tmp_path / "runs" / "state_w_basis.json"),
                "gpus": ["b200"],
                "targets": [
                    {
                        "id": "glm5_mla",
                        "name": "GLM5 MLA",
                        "category": "onchip_coupled",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "gpus": ["b200"],
                        "priority": "P0",
                        "e2e_share": 0.2,
                    }
                ],
            }
        ],
    }
    (tmp_path / "m.json").write_text("{}", encoding="utf-8")
    init_window_state(cfg, "w_basis", "sess-1")
    s_old = {
        "gpu": "b200",
        "round": 4,
        "verdict": "CONTINUE",
        "input_path": str(tmp_path / "r4.json"),
        "summary_path": str(tmp_path / "s4.json"),
        "items": [
            {
                "id": "glm5_mla",
                "status": "OPEN",
                "speedup": 1.45,
                "sol_practical_pct": 57.86,
                "sol_theo_pct": 47.5,
                "lat_base_us": 1530.0,
                "lat_cur_us": 1055.0,
                "ai": 1904.5,
                "tf": 1070.4,
                "metric_basis_sig": "1.168e+12|6.134e+08|1530|-|-",
                "trajectory": [{"label": "R1", "sol_practical_pct": 57.86, "ai": 1904.5, "tf": 1070.4}],
            }
        ],
    }
    sync_round_to_state(cfg, "w_basis", "sess-1", s_old)
    # Later round fixes accounting basis to E2E (higher FLOPs + bytes, lower speedup 1.34 & 53.8% SOL):
    # state MUST reset best_* to the new authoritative basis instead of keeping stale R4 57.86%!
    s_new = {
        "gpu": "b200",
        "round": 9,
        "verdict": "CONTINUE",
        "input_path": str(tmp_path / "r9.json"),
        "summary_path": str(tmp_path / "s9.json"),
        "items": [
            {
                "id": "glm5_mla",
                "status": "OPEN",
                "speedup": 1.34,
                "sol_practical_pct": 53.8,
                "sol_theo_pct": 44.2,
                "lat_base_us": 1844.6,
                "lat_cur_us": 1380.3,
                "ai": 2115.8,
                "tf": 995.8,
                "metric_basis_sig": "1.374e+12|6.496e+08|1845|-|-",
                "trajectory": [{"label": "R9", "sol_practical_pct": 53.8, "ai": 2115.8, "tf": 995.8}],
            }
        ],
    }
    st = sync_round_to_state(cfg, "w_basis", "sess-1", s_new)
    rec = st["target_matrix"]["glm5_mla::b200"]
    assert rec["best_speedup"] == pytest.approx(1.34)
    assert rec["best_sol_practical_pct"] == pytest.approx(53.8)
    assert rec["latest_sol_practical_pct"] == pytest.approx(53.8)
    assert rec["latest_ai"] == pytest.approx(2115.8)

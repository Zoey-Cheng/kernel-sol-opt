"""Tests for topology planner (`kso plan`) and memory/+1/receipt/small-M gates."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from kernel_sol_opt.cli import main as kso_main
from kernel_sol_opt.config import load_kso_config
from kernel_sol_opt.fusion import rank_fusion_candidates
from kernel_sol_opt.gate import sha256_file
from kernel_sol_opt.judge import evaluate_item
from kernel_sol_opt.planner import build_dependency_plan, emit_kso_yaml_from_plan, mine_trace_fusion_candidates
from kernel_sol_opt.report import render_live_board
from kernel_sol_opt.sol import compute_item_sol, load_gpu_specs


def _make_sample_repo(root: Path) -> Path:
    pkg = root / "src" / "sample_kernels"
    (pkg / "kernels" / "common").mkdir(parents=True)
    (pkg / "kernels" / "model_a").mkdir(parents=True)
    (pkg / "kernels" / "model_b").mkdir(parents=True)
    (pkg / "integrations").mkdir(parents=True)

    (pkg / "__init__.py").write_text("from . import kernels\n", encoding="utf-8")
    (pkg / "kernels" / "__init__.py").write_text(
        "from . import common, model_a, model_b\n", encoding="utf-8"
    )
    (pkg / "kernels" / "common" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "kernels" / "common" / "linear.py").write_text("def linear(): pass\n", encoding="utf-8")
    (pkg / "kernels" / "common" / "rms_norm.py").write_text("def norm(): pass\n", encoding="utf-8")
    (pkg / "kernels" / "common" / "ep_all2all.py").write_text("def ep(): pass\n", encoding="utf-8")
    (pkg / "kernels" / "common" / "arch.py").write_text("ARCH = 'sm100'\n", encoding="utf-8")

    (pkg / "kernels" / "model_a" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "kernels" / "model_a" / "attn.py").write_text(
        "from sample_kernels.kernels.common import linear, rms_norm\n", encoding="utf-8"
    )
    (pkg / "kernels" / "model_b" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "kernels" / "model_b" / "mla.py").write_text(
        "from sample_kernels.kernels.common import linear, ep_all2all\n", encoding="utf-8"
    )
    # Hub file that imports both models (must be pruned so model_a never picks up ep_all2all!)
    (pkg / "integrations" / "__init__.py").write_text(
        "from sample_kernels.kernels.model_a import attn\n"
        "from sample_kernels.kernels.model_b import mla\n"
        "from sample_kernels.kernels.common import linear\n",
        encoding="utf-8",
    )
    return root


def test_planner_ast_hub_pruning_and_kso_yaml(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path / "repo")
    topo = tmp_path / "topology.yaml"
    topo.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {"id": "model_a", "name": "Model-A", "aliases": ["model_a"]},
                    {"id": "model_b", "name": "Model-B", "aliases": ["model_b"]},
                ],
                "shared_modules": [
                    {"id": "linear", "name": "Linear", "bucket": "base", "patterns": ["common/linear*"]},
                    {"id": "rms_norm", "name": "RMSNorm", "bucket": "base", "patterns": ["common/rms_norm*"]},
                    {"id": "ep_all2all", "name": "EP All2All", "bucket": "fused_3d", "category": "comm_3d", "patterns": ["common/ep_all2all*"]},
                    {"id": "arch_util", "name": "Arch Util", "bucket": "utils", "patterns": ["common/arch*"]},
                ],
                "couplings_2d_to_3d": [
                    {"from_2d": "linear", "to_3d": "ep_all2all", "reason": "SM/TPC contention", "models": ["model_b"]}
                ],
                "fusion_candidates": [
                    {
                        "id": "fuse_norm_linear",
                        "name": "RMSNorm + Linear Fusion",
                        "fusion_dim": "2d",
                        "screen": "traffic",
                        "priority": "P0",
                        "models": ["model_a", "model_b"],
                        "rationale": "Eliminate intermediate HBM round-trip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    plan = build_dependency_plan(repo, topology_path=topo, gpu="b200")
    by_id = {m["id"]: m for m in plan["shared_modules"]}
    assert by_id["linear"]["models"] == ["model_a", "model_b"]
    assert by_id["rms_norm"]["models"] == ["model_a"]
    assert by_id["ep_all2all"]["models"] == ["model_b"]

    ordered_ids = [c["id"] for c in plan["candidates_ordered"]]
    assert "arch_util" not in ordered_ids
    assert ordered_ids[0] in ("fuse_norm_linear", "linear")

    kso_yaml_text = emit_kso_yaml_from_plan(plan, window_tag="bw_pr1", gpu="b200")
    out_yaml = tmp_path / "generated_kso.yaml"
    out_yaml.write_text(kso_yaml_text, encoding="utf-8")
    cfg = load_kso_config(out_yaml)
    assert [w["tag"] for w in cfg["windows"]] == ["bw_pr1_2d", "bw_pr1_3d"]
    assert cfg["windows"][1]["depends_windows"] == ["bw_pr1_2d"]


def test_cli_plan_command(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path / "repo")
    out_json = tmp_path / "plan.json"
    out_yaml = tmp_path / "kso_gen.yaml"
    rc = kso_main(["plan", "--repo", str(repo), "--gpu", "b200", "--out", str(out_json), "--emit-kso-yaml", str(out_yaml)])
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["stats"]["models"] == 2
    assert out_yaml.is_file()


def test_memory_plus1_receipt_and_small_m_gates(tmp_path: Path) -> None:
    specs = load_gpu_specs()
    gpu = specs["gpus"]["b200"]
    th = specs["stopping_thresholds"]

    prof_file = tmp_path / "ncu.txt"
    prof_file.write_text("sm__throughput.avg.pct_of_peak_sustained_elapsed 94.0\n", encoding="utf-8")

    base_item = {
        "id": "op1",
        "category": "single_2d",
        "precision": "bf16",
        "lat_base_us": 100.0,
        "lat_cur_us": 50.0,
        "bytes_fused": 3.5e8,
        "flops": 1.0e9,
        "profiler_artifact": {
            "tool": "ncu",
            "path": str(prof_file),
            "sha256": sha256_file(prof_file),
        },
    }

    # 1. Peak memory regression blocks even when fast
    r_mem = evaluate_item({**base_item, "peak_memory_ratio": 1.12}, gpu, th, [], [], strict=True)
    assert r_mem["status"] == "REGRESSION"
    assert "MEMORY_REGRESSION" in r_mem["reason"]

    # 2. +1 canary regression blocks even when fast
    r_p1 = evaluate_item({**base_item, "canary_plus1_ratio": 1.40}, gpu, th, [], [], strict=True)
    assert r_p1["status"] == "REGRESSION"
    assert "CANARY_PLUS1_REGRESSION" in r_p1["reason"]

    # 3. require_benchmark_receipt blocks DONE_SOL when missing, passes when provided
    r_norec = evaluate_item({**base_item, "require_benchmark_receipt": True}, gpu, th, [], [], strict=True)
    assert r_norec["status"] == "OPEN"
    assert "require_benchmark_receipt" in r_norec["reason"]

    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"passed": True, "tier": "fast"}), encoding="utf-8")
    r_rec = evaluate_item(
        {**base_item, "require_benchmark_receipt": True, "benchmark_receipt_path": str(receipt)},
        gpu,
        th,
        [],
        [],
        strict=True,
    )
    assert r_rec["status"] == "DONE_SOL"
    assert r_rec["benchmark_receipt_status"] == "verified"

    # 4. Small-M knee & hot_l2 regime detection in sol.py
    sol_small = compute_item_sol(
        {"category": "single_2d", "precision": "bf16", "bytes_fused": 4e6, "lat_cur_us": 6.0, "l2_regime": "hot_l2"},
        gpu,
    )
    assert sol_small["l2_regime"] == "hot_l2"
    assert sol_small["below_small_m_knee"] is True

    # 5. Memory/zero-copy fusion screen works in fusion.py
    scr = rank_fusion_candidates(
        [
            {
                "name": "fused_ce_head",
                "category": "onchip_coupled",
                "precision": "bf16",
                "flops": 1.0e12,
                "bytes_fused": 2.0e8,
                "saves_quadratic_memory": True,
                "saved_memory_bytes": 64 * 1024 * 1024,
            }
        ],
        gpu,
        layer_us=1000.0,
    )
    assert scr["selected_candidates"] == ["fused_ce_head"]
    assert scr["ranked"][0]["screen_source"] == "memory_copy_screen"


def test_trace_fusion_mining_and_3tab_command_board(tmp_path: Path) -> None:
    trace_file = tmp_path / "layer_trace.json"
    # Synthetic chrome trace format representing repeated rms_norm -> fp8_quant + an nccl barrier
    events = []
    t = 0.0
    for _ in range(4):
        events.append({"name": "triton_rms_norm_fwd", "cat": "kernel", "ph": "X", "ts": t, "dur": 25.0, "args": {"stream": 7}})
        t += 27.0
        events.append({"name": "fp8_dynamic_quant_kernel", "cat": "kernel", "ph": "X", "ts": t, "dur": 18.0, "args": {"stream": 7}})
        t += 20.0
        events.append({"name": "ncclDevKernel_AllReduce_RING", "cat": "kernel", "ph": "X", "ts": t, "dur": 40.0, "args": {"stream": 7}})
        t += 45.0
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    mined = mine_trace_fusion_candidates(trace_file)
    assert mined["events_parsed"] == 12
    assert len(mined["candidates"]) == 1
    cand = mined["candidates"][0]
    assert cand["source_ops"] == ["rms_norm_fwd", "fp8_dynamic_quant_kernel"]
    assert cand["occurrences"] == 4
    assert cand["priority"] == "P0"

    # Verify 3-Tab Multi-Window Command Board merges live summaries + plan_doc
    live_dir = tmp_path / "live_rounds"
    (live_dir / "w_2d").mkdir(parents=True)
    (live_dir / "w_3d").mkdir(parents=True)
    (live_dir / "w_2d" / "b200_latest_summary.json").write_text(
        json.dumps(
            {
                "gpu": "b200",
                "round": 2,
                "verdict": "ALLOW_STOP",
                "items": [
                    {
                        "id": "linear_sm100",
                        "name": "Linear SM100",
                        "category": "single_2d",
                        "status": "DONE_SOL",
                        "speedup": 1.42,
                        "sol_practical_pct": 94.0,
                        "ai": 250.0,
                        "tf": 1700.0,
                        "trajectory": [{"label": "R0", "sol_practical_pct": 66.0, "ai": 250.0, "tf": 1200.0}, {"label": "R2", "sol_practical_pct": 94.0, "ai": 250.0, "tf": 1700.0}],
                        "reason": "Cleared",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "w_3d" / "b200_latest_summary.json").write_text(
        json.dumps(
            {
                "gpu": "b200",
                "round": 1,
                "verdict": "CONTINUE_NEXT_ROUND",
                "items": [
                    {
                        "id": "fused3d_tp_tree",
                        "name": "TP Tree",
                        "category": "comm_3d",
                        "status": "OPEN",
                        "speedup": 1.05,
                        "ratio_base": 1.25,
                        "ratio_vs_practical_overlap": 1.12,
                        "trajectory": [{"label": "R0", "ratio": 1.25}, {"label": "R1", "ratio": 1.12}],
                        "reason": "Overlap bubble remains",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    plan_doc = {
        "gpu": "b200",
        "package": "demo_pkg",
        "candidates_ordered": [
            {"id": "linear_sm100", "name": "Linear SM100", "category": "single_2d", "bucket": "base", "priority": "P0", "models": ["m1", "m2"], "source_kind": "shared_base"},
            {"id": "fuse2d_norm_fp8", "name": "Norm+FP8 Fuse", "category": "onchip_coupled", "bucket": "fused_2d", "priority": "P0", "models": ["m1"], "source_kind": "fusion_2d", "gap_note": "Save HBM pass"},
        ],
        "couplings_2d_to_3d": [{"from_2d": "linear_sm100", "to_3d": "fused3d_tp_tree", "reason": "CTA tile alters TP overlap"}],
    }
    board_out = tmp_path / "live_board.html"
    res = render_live_board(live_dir, board_out, plan_doc=plan_doc)
    assert res["cleared"] == 1
    assert res["total"] == 2
    assert res["planned_pending"] == 1
    html_txt = board_out.read_text(encoding="utf-8")
    assert "RECHECK 3D" in html_txt
    assert "Norm+FP8 Fuse" in html_txt
    assert "2D Practical Roofline" in html_txt
    assert "3D Multi-GPU Overlap" in html_txt

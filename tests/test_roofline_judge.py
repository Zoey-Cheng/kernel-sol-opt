from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
JUDGE_MOD = [sys.executable, "-m", "kernel_sol_opt.roofline_judge"]


def _run_judge(inp: Path, out_dir: Path, targets: Path | None = None) -> tuple[int, dict | None, str]:
    cmd = [*JUDGE_MOD, "--input", str(inp), "--out-dir", str(out_dir), "--no-live-sync"]
    if targets is not None:
        cmd.extend(["--targets", str(targets)])
    p = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    data = json.loads(inp.read_text(encoding="utf-8"))
    summary_p = out_dir / f"{data['gpu']}_r{data['round']}_loop_judge.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else None
    return p.returncode, summary, p.stdout


def test_beyond_sota_profiler_state_machine(tmp_path: Path) -> None:
    """v5: passing SOTA never stops; must use ncu/nsys profiler until >=90% physical SOL or judge-signed physical wall."""
    # 1. Hit old SOTA stop_pct=72% (75%) without profiler -> PROFILE_DEEP_DIVE (exit 2)
    r1 = tmp_path / "round_1.json"
    r1.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 1,
        "items": [{"id": "attn", "name": "H100 FA3", "category": "single_2d", "sol_cur_pct": 75.0, "stop_pct": 72.0, "lat_base_us": 100.0, "lat_cur_us": 70.0}],
    }))
    rc, s, _ = _run_judge(r1, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "PROFILE_DEEP_DIVE"

    # 2. Reaches 91% physical SOL without profiler evidence -> still PROFILE_DEEP_DIVE
    r2 = tmp_path / "round_2.json"
    r2.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 2,
        "items": [{"id": "attn", "name": "H100 FA3", "category": "single_2d", "sol_cur_pct": 91.0, "stop_pct": 72.0, "lat_base_us": 100.0, "lat_cur_us": 58.0}],
    }))
    rc, s, _ = _run_judge(r2, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "PROFILE_DEEP_DIVE"

    # 3. Reaches 91% physical SOL WITH ncu evidence -> STOP_PHYSICAL_SOL (exit 0)
    r3 = tmp_path / "round_3.json"
    r3.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 3,
        "items": [{
            "id": "attn", "name": "H100 FA3", "category": "single_2d",
            "sol_cur_pct": 91.0, "stop_pct": 72.0, "lat_base_us": 100.0, "lat_cur_us": 58.0,
            "profiler_used": True, "profiler_tool": "ncu",
            "profiler_evidence": "ncu /tmp/fa3.ncu-rep TC=91.2% stall_math=74% spill=0",
        }],
    }))
    rc, s, _ = _run_judge(r3, tmp_path)
    assert rc == 0 and s["verdict"] == "ALLOW_STOP" and s["items"][0]["status"] == "STOP_PHYSICAL_SOL"

    # 4. Mid-air 55% + 2 stalled rounds + ncu report + judge_signed -> STOP_PHYSICAL_WALL (exit 0)
    r4 = tmp_path / "round_4.json"
    r4.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 4,
        "items": [{
            "id": "sparse", "name": "Sparse Attn", "category": "single_2d",
            "sol_cur_pct": 55.0, "stop_pct": 40.0, "lat_base_us": 100.0, "lat_cur_us": 50.0,
            "recent_round_gains_pct": [0.9, 0.3],
            "profiler_used": True, "profiler_tool": "ncu",
            "profiler_evidence": "ncu /tmp/sparse.ncu-rep dram_bw=89% L2_hit=28% spill=0",
            "judge_signed": True,
        }],
    }))
    rc, s, _ = _run_judge(r4, tmp_path)
    assert rc == 0 and s["verdict"] == "ALLOW_STOP" and s["items"][0]["status"] == "STOP_PHYSICAL_WALL"


def test_missing_targets_rejected_with_exit_3(tmp_path: Path) -> None:
    t = tmp_path / "targets.json"
    t.write_text(json.dumps({"required_targets": [{"id": "op_a"}, {"id": "op_b"}]}))
    r1 = tmp_path / "round_1.json"
    r1.write_text(json.dumps({"gpu": "b200", "round": 1, "items": [{"id": "op_a", "name": "A", "sol_cur_pct": 50.0, "lat_base_us": 10.0, "lat_cur_us": 10.0}]}))
    rc, _, out = _run_judge(r1, tmp_path, targets=t)
    assert rc == 3 and "REJECT_INCOMPLETE_REPORT" in out


def test_regression_blocks_stop(tmp_path: Path) -> None:
    r1 = tmp_path / "round_1.json"
    r1.write_text(json.dumps({
        "gpu": "b200", "round": 1,
        "items": [{"id": "op_r", "name": "RegOp", "sol_cur_pct": 80.0, "stop_pct": 70.0, "lat_base_us": 100.0, "lat_cur_us": 115.0, "sota_web_verified": True, "oss_sota_source": "bench"}],
    }))
    rc, s, _ = _run_judge(r1, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "REGRESSION"


def test_2d_and_webgl_3d_html_rendered(tmp_path: Path) -> None:
    ex_round = REPO_ROOT / "contracts" / "examples" / "round_example.json"
    ex_targets = REPO_ROOT / "contracts" / "examples" / "targets_example.json"
    rc, s, _ = _run_judge(ex_round, tmp_path, targets=ex_targets)
    assert rc == 2
    html = Path(s["html"]).read_text(encoding="utf-8")
    assert 'id="gl-3d"' in html
    assert "WebGL" in html
    assert "SOL%" in html


def test_per_gpu_default_stop_threshold_differs(tmp_path: Path) -> None:
    """H20 default BF16 GEMM threshold (85%) must not be satisfied by B200 threshold (70%)."""
    r_h20 = tmp_path / "round_1.json"
    r_h20.write_text(json.dumps({
        "gpu": "h20", "round": 1,
        "items": [{"id": "gemm", "name": "H20 GEMM", "category": "single_2d", "sol_cur_pct": 75.0, "lat_base_us": 100.0, "lat_cur_us": 80.0, "sota_web_verified": True, "oss_sota_source": "cuBLASLt_H20"}],
    }))
    rc, s, _ = _run_judge(r_h20, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "OPEN"

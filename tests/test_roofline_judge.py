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


def test_three_stage_sota_state_machine(tmp_path: Path) -> None:
    """Verify: hit line -> VERIFY_SOTA -> raise/confirm -> PROBE_SOTA -> >=1.5% keep digging -> <1.5% STOP_SOTA."""
    # 1. Hit old stop_pct=65% without web verification -> VERIFY_SOTA (exit 2)
    r1 = tmp_path / "round_1.json"
    r1.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 1,
        "items": [{"id": "attn", "name": "H100 FA3", "category": "single_2d", "sol_cur_pct": 66.0, "stop_pct": 65.0, "lat_base_us": 100.0, "lat_cur_us": 80.0}],
    }))
    rc, s, _ = _run_judge(r1, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "VERIFY_SOTA"

    # 2. Web check discovers H100 FA3 SOTA is 72% -> raise stop_pct -> OPEN
    r1.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 1,
        "items": [{"id": "attn", "name": "H100 FA3", "category": "single_2d", "sol_cur_pct": 66.0, "stop_pct": 72.0, "lat_base_us": 100.0, "lat_cur_us": 80.0, "sota_web_verified": True, "oss_sota_source": "FA3_H100_bench"}],
    }))
    rc, s, _ = _run_judge(r1, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "OPEN"

    # 3. Round 2 reaches verified 75% -> PROBE_SOTA (must dig 1 more round)
    r2 = tmp_path / "round_2.json"
    r2.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 2,
        "items": [{"id": "attn", "name": "H100 FA3", "category": "single_2d", "sol_cur_pct": 75.0, "stop_pct": 72.0, "lat_base_us": 100.0, "lat_cur_us": 70.4, "sota_web_verified": True, "oss_sota_source": "FA3_H100_bench"}],
    }))
    rc, s, _ = _run_judge(r2, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "PROBE_SOTA"

    # 4. Round 3 extra probe gains +5% -> PROBE_SOTA (continue riding gain)
    r3 = tmp_path / "round_3.json"
    r3.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 3,
        "items": [{"id": "attn", "name": "H100 FA3", "category": "single_2d", "sol_cur_pct": 79.0, "stop_pct": 72.0, "lat_base_us": 100.0, "lat_cur_us": 66.8, "sota_web_verified": True, "oss_sota_source": "FA3_H100_bench"}],
    }))
    rc, s, _ = _run_judge(r3, tmp_path)
    assert rc == 2 and s["items"][0]["status"] == "PROBE_SOTA"

    # 5. Round 4 extra probe only +0.4% -> STOP_SOTA (exit 0)
    r4 = tmp_path / "round_4.json"
    r4.write_text(json.dumps({
        "gpu": "h100_sxm", "round": 4,
        "items": [{"id": "attn", "name": "H100 FA3", "category": "single_2d", "sol_cur_pct": 79.4, "stop_pct": 72.0, "lat_base_us": 100.0, "lat_cur_us": 66.5, "sota_web_verified": True, "oss_sota_source": "FA3_H100_bench"}],
    }))
    rc, s, _ = _run_judge(r4, tmp_path)
    assert rc == 0 and s["verdict"] == "ALLOW_STOP" and s["items"][0]["status"] == "STOP_SOTA"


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

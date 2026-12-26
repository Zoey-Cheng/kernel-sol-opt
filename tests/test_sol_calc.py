from pathlib import Path
import yaml

from kernel_sol_opt.sol_calc import DEFAULT_GPU_SPECS, evaluate_bucket


def test_sol_calc_all_four_categories() -> None:
    hw = yaml.safe_load(DEFAULT_GPU_SPECS.read_text(encoding="utf-8"))
    gpu = hw["gpus"]["b200"]
    th = hw["stopping_thresholds"]
    per_b200 = hw["per_gpu_stopping_thresholds"]["b200"]

    # 1. single_kernel
    r1 = evaluate_bucket(
        {"name": "M=32K", "flops": 1e14, "bytes_fused": 1e10, "measured_us": 60.0},
        {"category": "single_kernel", "precision": "bf16", "roof_subtype": "tc_gemm"},
        gpu, th, per_b200,
    )
    assert r1["bound"] == "COMPUTE" and r1["sol_pct"] > 70.0

    # 2. multi_kernel_serial (1.02 TFLOP = 226.7 us compute vs 3.5 GB unfused = 437.5 us HBM)
    r2 = evaluate_bucket(
        {"name": "MoE 32K", "flops": 1.02e12, "bytes_fused": 1.1e9, "bytes_unfused": 3.5e9, "measured_us": 560.0},
        {"category": "multi_kernel_serial", "precision": "fp8", "roof_subtype": "tc_moe"},
        gpu, th, per_b200,
    )
    assert r2["unfused_sol_pct"] > r2["fused_sol_pct"] and "OPEN-FUSE" in r2["verdict"]

    # 3. comm_hybrid
    r3 = evaluate_bucket(
        {"name": "EP8", "comm_bytes": 5.85e9, "comm_link": "nvlink", "t_local_us": 14500.0, "measured_us": 19160.0},
        {"category": "comm_hybrid", "precision": "bf16"},
        gpu, th, per_b200,
    )
    assert r3["ratio_vs_ideal"] > 1.15 and "OPEN" in r3["verdict"]

    # 4. onchip_coupled
    r4 = evaluate_bucket(
        {"name": "Sparse MLA", "flops": 1e13, "bytes_fused": 1e9, "measured_us": 200.0},
        {"category": "onchip_coupled", "precision": "bf16"},
        gpu, th, per_b200,
    )
    assert "PROFILE-NCU" in r4["verdict"]


def test_gate_runner_forbids_missing_real_manifest() -> None:
    import pytest
    from kernel_sol_opt.gate_runner import verify_real_data_manifest

    with pytest.raises(RuntimeError, match="Synthetic fallback is strictly forbidden"):
        verify_real_data_manifest(None)

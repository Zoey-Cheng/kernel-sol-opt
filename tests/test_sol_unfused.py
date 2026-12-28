"""Unit tests for SOLAR pre-hoc Fused vs Unfused SOL computation in sol.py."""
from __future__ import annotations

import pytest

from kernel_sol_opt.sol import compute_item_sol, load_gpu_specs


def test_2d_unfused_sol_is_prehoc_and_independent_of_latency() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    item_slow = {
        "category": "single_2d",
        "precision": "fp8",
        "flops": 3.221225472e12,
        "bytes_fused": 890961920.0,
        "t_unfused_us": 1477.6,
        "lat_cur_us": 2480.6,
    }
    item_fast = {**item_slow, "lat_cur_us": 1965.1}
    r_slow = compute_item_sol(item_slow, b200)
    r_fast = compute_item_sol(item_fast, b200)
    assert r_slow["unfused_sol_pct"] == pytest.approx(62.29, rel=1e-2)
    # Pre-hoc Unfused SOL must NOT move when measured latency improves
    assert r_slow["unfused_sol_pct"] == r_fast["unfused_sol_pct"]
    assert r_fast["sol_practical_pct"] > r_slow["sol_practical_pct"]


def test_2d_atomic_kernel_has_no_separate_unfused_sol() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    item = {
        "category": "single_2d",
        "precision": "bf16",
        "flops": 4.0265e9,
        "bytes_fused": 2013831168.0,
        "lat_cur_us": 319.5,
    }
    r = compute_item_sol(item, b200)
    assert r["unfused_sol_pct"] is None


def test_3d_hybrid_vs_pure_comm_unfused_sol() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    hybrid = {
        "category": "comm_3d",
        "t_local_us": 4321.6,
        "t_comm_us": 3770.0,
        "lat_cur_us": 5112.2,
    }
    r_h = compute_item_sol(hybrid, b200)
    expected = (4321.6 / (4321.6 + 3770.0)) * 100.0
    assert r_h["unfused_sol_pct"] == pytest.approx(expected, rel=1e-3)

    pure_comm = {
        "category": "comm_3d",
        "t_local_us": 0.0,
        "t_comm_us": 468.6,
        "lat_cur_us": 479.3,
    }
    r_p = compute_item_sol(pure_comm, b200)
    assert r_p["unfused_sol_pct"] is None

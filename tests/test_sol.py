"""Tests for kernel_sol_opt.sol and gate.verify_real_data_manifest (F5, B2, B4)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernel_sol_opt.gate import compute_paired_ci, sha256_file, verify_real_data_manifest
from kernel_sol_opt.sol import compute_item_sol, evaluate_spec, load_gpu_specs


def test_2d_theo_excludes_t_floor_f5() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    # Fast small-M multistage kernel (lat=10us < 15us multistage floor)
    # 1e10 FLOPs at 2250 TF/s theo = 4.44us -> sol_theo_pct = 44.4% (must NOT exceed 100.5%!)
    m = compute_item_sol(
        {
            "category": "single_2d",
            "precision": "bf16",
            "latency_floor_class": "multistage",
            "flops": 1.0e10,
            "bytes_fused": 1.0e7,
            "lat_cur_us": 10.0,
        },
        b200,
    )
    assert m["sol_theo_pct"] is not None
    assert m["sol_theo_pct"] < 50.0
    assert m["sol_practical_pct"] == pytest.approx(150.0, rel=1e-2)  # practical includes 15us floor


def test_3d_theo_vs_practical_b200_b4() -> None:
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    # 90 MB comm in 150 us -> 600 GB/s achieved (> 450 GB/s practical, < 900 GB/s theoretical NVLink5)
    m = compute_item_sol(
        {
            "category": "comm_3d",
            "precision": "fp8",
            "comm_link": "nvlink",
            "comm_bytes": 90e6,
            "t_local_us": 100.0,
            "t_local_theo_us": 80.0,
            "lat_cur_us": 150.0,
        },
        b200,
    )
    # Practical floor = 90e6 / 450e3 = 200us -> ratio_prac = 0.75 <= 1.03 (passes DONE_SOL!)
    assert m["ratio_vs_practical_overlap"] == pytest.approx(0.75, rel=1e-2)
    # Theoretical floor = 90e6 / 900e3 = 100us -> ratio_theo = 1.50 > 0.995 (must NOT trigger FLOOR_INVALIDATED!)
    assert m["ratio_vs_theo_floor"] == pytest.approx(1.50, rel=1e-2)


def test_specs_overlay_and_evaluate_spec(tmp_path: Path) -> None:
    ov = tmp_path / "overlay.yaml"
    ov.write_text("gpus:\n  b200:\n    bf16_tc_practical_tflops: 1900.0\n", encoding="utf-8")
    specs = load_gpu_specs(overlay_path=ov)
    assert specs["gpus"]["b200"]["bf16_tc_practical_tflops"] == 1900.0
    res = evaluate_spec(
        {
            "op": "bf16_gemm",
            "gpu": "b200",
            "category": "single_2d",
            "precision": "bf16",
            "buckets": [{"name": "32k", "flops": 1.9e11, "bytes_fused": 1e8, "lat_cur_us": 100.0}],
        },
        specs,
    )
    assert res["buckets"][0]["meets_sol"] is True


def test_real_data_manifest_disk_sha_b2(tmp_path: Path) -> None:
    data_file = tmp_path / "real_batch.bin"
    data_file.write_bytes(b"real-production-weights-sample")
    good_sha = sha256_file(data_file)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps({"files": [{"path": "real_batch.bin", "sha256": good_sha}]}), encoding="utf-8")
    info = verify_real_data_manifest(mpath, verify_files=True)
    assert info["verified_on_disk"] == 1

    # Tamper data file -> must fail!
    data_file.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_real_data_manifest(mpath, verify_files=True)

    # Missing file -> must fail!
    mpath.write_text(json.dumps({"files": [{"path": "missing.bin", "sha256": good_sha}]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        verify_real_data_manifest(mpath, verify_files=True)

    # Synthetic marker -> must fail!
    mpath.write_text(json.dumps({"files": [{"path": "synthetic_randn.bin", "sha256": good_sha}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="synthetic"):
        verify_real_data_manifest(mpath, verify_files=True)


def test_paired_ci() -> None:
    ci = compute_paired_ci([100.0] * 10, [80.0] * 10)
    assert ci["speedup"] == pytest.approx(1.25, rel=1e-3)
    assert ci["ci_lo"] > 1.24 and ci["ci_hi"] < 1.26

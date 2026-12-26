#!/usr/bin/env python3
"""双轨硬门禁与真实负载 ABBA 配对验收脚手架。

约束：
1. 严禁使用合成样本兜底；未提供 --real-data-manifest 直接报错退出。
2. forward_0ulp 模式要求逐比特 0-ULP（变批不变 + 训推对拍）；backward_tol 模式走数值容差。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable
import yaml


@dataclass(frozen=True)
class GateResult:
    passed: bool
    mode: str
    max_ulp_diff: int | None
    max_abs_diff: float | None
    median_base_us: float
    median_cand_us: float
    speedup: float
    detail: str


def verify_real_data_manifest(manifest_path: Path | None) -> dict:
    """Refuse to run without a real data manifest (synthetic fallback is strictly forbidden)."""
    if manifest_path is None or not manifest_path.exists():
        raise RuntimeError(
            "Missing --real-data-manifest. Synthetic fallback is strictly forbidden; "
            "provide a real model/dataset manifest before running gate verification."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def check_forward_0ulp_tensors(ref_tensor, cand_tensor) -> tuple[bool, int]:
    """Bitwise 0-ULP check: compares raw byte patterns including NaN payloads."""
    import torch

    if ref_tensor.shape != cand_tensor.shape or ref_tensor.dtype != cand_tensor.dtype:
        return False, -1
    ref_bits = ref_tensor.contiguous().view(torch.uint8)
    cand_bits = cand_tensor.contiguous().view(torch.uint8)
    mismatches = int((ref_bits != cand_bits).sum().item())
    return mismatches == 0, mismatches


def check_backward_tolerance(ref_tensor, cand_tensor, rtol: float = 1e-2, atol: float = 1e-2) -> tuple[bool, float]:
    """Standard numerical tolerance check for backward gradients."""
    import torch

    diff = (ref_tensor.float() - cand_tensor.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    ok = bool(torch.allclose(ref_tensor.float(), cand_tensor.float(), rtol=rtol, atol=atol))
    return ok, max_abs


def abba_paired_benchmark_us(
    run_base: Callable[[], None],
    run_cand: Callable[[], None],
    warmup: int = 20,
    rounds: int = 40,
) -> tuple[float, float]:
    """Same-GPU ABBA paired timing to cancel thermal droop and clock drift."""
    import statistics
    import torch

    for _ in range(warmup):
        run_base()
        run_cand()
    torch.cuda.synchronize()

    base_times: list[float] = []
    cand_times: list[float] = []
    for _ in range(rounds):
        for fn, bucket in ((run_base, base_times), (run_cand, cand_times), (run_cand, cand_times), (run_base, base_times)):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            bucket.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(base_times), statistics.median(cand_times)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate operator gate contract before running on GPU.")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--real-data-manifest", type=Path, required=False)
    parser.add_argument("--dry-run", action="store_true", help="Validate spec & gate contract only (no GPU)")
    args = parser.parse_args()

    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    mode = spec["gate_mode"]
    if mode not in ("forward_0ulp", "backward_tol"):
        raise ValueError(f"Invalid gate_mode: {mode}")

    if args.dry_run:
        print(f"[DRY-RUN OK] spec={spec['id']} | gate_mode={mode} | buckets={len(spec['buckets'])}")
        if mode == "forward_0ulp":
            constraints = spec.get("forward_0ulp_constraints", [])
            if not constraints:
                raise ValueError("forward_0ulp spec must declare forward_0ulp_constraints")
            print(f"  locked forward constraints: {len(constraints)} rules")
        return

    verify_real_data_manifest(args.real_data_manifest)
    raise NotImplementedError("Attach a real GPU operator adapter to execute live gate.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""4 类算子物理光速（SOL）与分卡独立停手线自动算账 CLI。

100% = 芯片理论峰值；优先读取 hardware/gpu_specs.yaml 的 per_gpu_stopping_thresholds[gpu]，
绝不跨卡套用同一套停手百分比。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import yaml


DEFAULT_GPU_SPECS = Path(__file__).resolve().parent.parent / "hardware" / "gpu_specs.yaml"


def _peak_tflops(gpu: dict[str, Any], precision: str) -> float:
    mapping = {
        "bf16": gpu["bf16_tc_tflops"],
        "fp8": gpu["fp8_tc_tflops"],
        "fp32_simt": gpu["fp32_simt_tflops"],
    }
    if precision not in mapping:
        raise ValueError(f"Unsupported precision: {precision}")
    return float(mapping[precision])


def _stop_pct_for_single(
    thresholds: dict[str, Any],
    per_gpu_th: dict[str, Any],
    subtype: str,
    precision: str,
    bound: str,
) -> float:
    st = thresholds["single_kernel"]
    if bound == "HBM":
        return float(per_gpu_th.get("hbm_bound_sol_pct", st["hbm_bound_sol_pct"]))
    if subtype == "tc_gemm":
        k = "tc_gemm_fp8_sol_pct" if precision == "fp8" else "tc_gemm_bf16_sol_pct"
        return float(per_gpu_th.get(k, st[k]))
    if subtype == "tc_moe":
        k = "tc_moe_fp8_sol_pct" if precision == "fp8" else "tc_moe_bf16_sol_pct"
        return float(per_gpu_th.get(k, st[k]))
    k = f"{subtype}_sol_pct"
    return float(per_gpu_th.get(k, st.get(k, st["tc_gemm_bf16_sol_pct"])))


def _stop_pct_for_multi(
    thresholds: dict[str, Any],
    per_gpu_th: dict[str, Any],
    subtype: str,
    precision: str,
) -> float:
    ms = thresholds["multi_kernel_serial"]
    by_sub = ms.get("by_subtype", {})
    if subtype == "tc_moe":
        sub_k = "tc_moe_fp8" if precision == "fp8" else "tc_moe_bf16"
        return float(per_gpu_th.get(f"{sub_k}_sol_pct", by_sub.get(sub_k, ms["default_fused_stop_pct"])))
    return float(per_gpu_th.get(f"{subtype}_sol_pct", by_sub.get(subtype, ms["default_fused_stop_pct"])))


def evaluate_bucket(
    bucket: dict[str, Any],
    spec: dict[str, Any],
    gpu: dict[str, Any],
    thresholds: dict[str, Any],
    per_gpu_th: dict[str, Any] | None = None,
) -> dict[str, Any]:
    per_gpu_th = per_gpu_th or {}
    category = spec["category"]
    precision = spec["precision"]
    subtype = spec.get("roof_subtype", "tc_gemm")
    floor_cls = spec.get("latency_floor_class", "simple")

    peak_tf = _peak_tflops(gpu, precision)
    hbm_tb = float(gpu["hbm_bw_tb_s"])
    t_floor = float(gpu["latency_floor_us"][floor_cls])

    flops = float(bucket.get("flops", 0.0))
    bytes_fused = float(bucket.get("bytes_fused", bucket.get("bytes", 0.0)))
    measured_us = float(bucket["measured_us"])

    t_math_us = flops / (peak_tf * 1e6) if flops > 0 else 0.0
    t_hbm_fused_us = bytes_fused / (hbm_tb * 1e6) if bytes_fused > 0 else 0.0
    t_sol_fused_us = max(t_floor, t_math_us, t_hbm_fused_us)

    ai = (flops / bytes_fused) if bytes_fused > 0 else 0.0
    ridge = peak_tf / hbm_tb

    out: dict[str, Any] = {
        "bucket": bucket["name"],
        "measured_us": measured_us,
        "t_floor_us": t_floor,
        "t_math_us": t_math_us,
        "t_hbm_fused_us": t_hbm_fused_us,
        "ai": ai,
        "ridge": ridge,
    }

    if category == "single_kernel":
        sol_pct = (t_sol_fused_us / measured_us) * 100.0 if measured_us > 0 else 0.0
        if t_floor >= max(t_math_us, t_hbm_fused_us):
            bound = "LATENCY_FLOOR"
            verdict = "STOP (受限于延迟底)" if measured_us <= t_floor * 1.25 else "OPEN (压启动/同步开销)"
        else:
            bound = "COMPUTE" if t_math_us >= t_hbm_fused_us else "HBM"
            stop_pct = _stop_pct_for_single(thresholds, per_gpu_th, subtype, precision, bound)
            verdict = (
                f"REACHED ({sol_pct:.1f}% >= {stop_pct:.0f}%，进 VERIFY_SOTA 联网核对后再探 1 轮)"
                if sol_pct >= stop_pct
                else f"OPEN (距该卡停手线 {stop_pct:.0f}% 差 {stop_pct - sol_pct:.1f}%)"
            )
        out.update({"t_sol_us": t_sol_fused_us, "sol_pct": sol_pct, "bound": bound, "verdict": verdict})

    elif category == "multi_kernel_serial":
        sub_kernels = bucket.get("sub_kernels")
        if sub_kernels:
            t_floor_sub = float(gpu["latency_floor_us"]["simple"])
            t_sol_unfused_us = sum(
                max(
                    t_floor_sub,
                    float(sk.get("flops", 0.0)) / (peak_tf * 1e6),
                    float(sk.get("bytes", 0.0)) / (hbm_tb * 1e6),
                )
                for sk in sub_kernels
            )
        else:
            bytes_unfused = float(bucket.get("bytes_unfused", bytes_fused))
            t_hbm_unfused_us = bytes_unfused / (hbm_tb * 1e6)
            t_sol_unfused_us = max(t_floor, t_math_us, t_hbm_unfused_us)
        fused_sol_pct = (t_sol_fused_us / measured_us) * 100.0
        unfused_sol_pct = (t_sol_unfused_us / measured_us) * 100.0
        fusion_headroom_pct = (
            ((t_sol_unfused_us - t_sol_fused_us) / t_sol_unfused_us * 100.0) if t_sol_unfused_us > 0 else 0.0
        )
        stop_pct = _stop_pct_for_multi(thresholds, per_gpu_th, subtype, precision)
        min_gain = float(thresholds["multi_kernel_serial"].get("min_fusion_gain_pct_to_open", 12.0))
        if fusion_headroom_pct >= min_gain and fused_sol_pct < stop_pct + 15.0:
            verdict = f"OPEN-FUSE (不融合已 {unfused_sol_pct:.0f}%，保序融合理论可再省 {fusion_headroom_pct:.0f}%)"
        elif fused_sol_pct >= stop_pct:
            verdict = f"REACHED (达该卡下界 {stop_pct:.0f}%，进 VERIFY_SOTA 联网核对后再探 1 轮)"
        else:
            verdict = f"OPEN (距该卡停手线 {stop_pct:.0f}% 差 {stop_pct - fused_sol_pct:.1f}%)"
        out.update({
            "t_sol_unfused_us": t_sol_unfused_us,
            "t_sol_fused_us": t_sol_fused_us,
            "unfused_sol_pct": unfused_sol_pct,
            "fused_sol_pct": fused_sol_pct,
            "verdict": verdict,
        })

    elif category == "comm_hybrid":
        comm_bytes = float(bucket["comm_bytes"])
        link = bucket.get("comm_link", "nvlink")
        bw_gb_s = float(gpu["nvlink_uni_gb_s"] if link == "nvlink" else gpu["ib_uni_gb_s"])
        t_comm_us = comm_bytes / (bw_gb_s * 1e3)
        t_local_us = float(bucket.get("t_local_us", max(t_math_us, t_hbm_fused_us)))
        t_ideal_max = max(t_floor, t_local_us, t_comm_us)
        t_serial_sum = t_local_us + t_comm_us
        ratio_vs_ideal = measured_us / t_ideal_max
        limit = float(thresholds["comm_hybrid"]["max_ratio_vs_ideal_overlap"])
        verdict = (
            f"REACHED (<= {limit:.2f}x 理想重叠底，核对 SOTA 后再探 1 轮)"
            if ratio_vs_ideal <= limit
            else f"OPEN (比理想重叠慢 {ratio_vs_ideal:.2f}x，查通信隐藏)"
        )
        out.update({
            "t_local_us": t_local_us,
            "t_comm_us": t_comm_us,
            "t_ideal_max_us": t_ideal_max,
            "t_serial_sum_us": t_serial_sum,
            "ratio_vs_ideal": ratio_vs_ideal,
            "verdict": verdict,
        })

    elif category == "onchip_coupled":
        sol_pct = (t_sol_fused_us / measured_us) * 100.0 if measured_us > 0 else 0.0
        out.update({
            "t_sol_us": t_sol_fused_us,
            "sol_pct": sol_pct,
            "verdict": "PROFILE-NCU (片上/稀疏耦合算子，以 ncu Stall + 同卡开源 SOTA 对拍判停手)",
        })
    else:
        raise ValueError(f"Unknown category: {category}")

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute SOL bounds and per-GPU tiered stopping verdict.")
    parser.add_argument("--spec", type=Path, required=True, help="Operator YAML spec path")
    parser.add_argument("--gpu-specs", type=Path, default=DEFAULT_GPU_SPECS, help="Hardware specs YAML")
    args = parser.parse_args()

    hw = yaml.safe_load(args.gpu_specs.read_text(encoding="utf-8"))
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    gpu_name = spec["gpu"]
    gpu = hw["gpus"][gpu_name]
    thresholds = hw["stopping_thresholds"]
    per_gpu_th = hw.get("per_gpu_stopping_thresholds", {}).get(gpu_name, {})

    print(f"=== SOL 账本: {spec['id']} | GPU={gpu_name} ({gpu['arch']}) | 类别={spec['category']} | 门禁={spec['gate_mode']} ===")
    for b in spec["buckets"]:
        r = evaluate_bucket(b, spec, gpu, thresholds, per_gpu_th)
        if spec["category"] == "multi_kernel_serial":
            print(
                f"  - {r['bucket']}: 实测 {r['measured_us']:.1f} us | "
                f"不融合底 {r['t_sol_unfused_us']:.1f} us ({r['unfused_sol_pct']:.1f}%) | "
                f"融合底 {r['t_sol_fused_us']:.1f} us ({r['fused_sol_pct']:.1f}%) | 判定: {r['verdict']}"
            )
        elif spec["category"] == "comm_hybrid":
            print(
                f"  - {r['bucket']}: 实测 {r['measured_us']:.1f} us | "
                f"理想重叠 max={r['t_ideal_max_us']:.1f} us | 串行和 sum={r['t_serial_sum_us']:.1f} us | "
                f"判定: {r['verdict']}"
            )
        else:
            print(
                f"  - {r['bucket']}: 实测 {r['measured_us']:.1f} us | "
                f"光速底 {r['t_sol_us']:.1f} us ({r['sol_pct']:.1f}%) | AI={r['ai']:.1f} (拐点 {r['ridge']:.0f}) | "
                f"判定: {r['verdict']}"
            )


if __name__ == "__main__":
    main()

"""Hardware Speed-of-Light (SOL) calculator for 2D & 3D GPU kernels.

Design invariants (post Round 1 & Round 2 audit):
- F5: `t_sol_theo` excludes `t_floor` so fast small-M kernels never false-trigger
      FLOOR_INVALIDATED (>100.5% theoretical peak).
- B4: 3D kernels compute BOTH `ratio_vs_theo_floor` (using theoretical chip/NVLink/IB
      peaks for FLOOR_INVALIDATED) AND `ratio_vs_practical_overlap` (using calibrated
      practical ceilings for DONE_SOL).
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DATA_SPECS = Path(__file__).resolve().parent / "data" / "gpu_specs.yaml"


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_gpu_specs(specs_path: Path | str | None = None, overlay_path: Path | str | None = None) -> dict[str, Any]:
    if specs_path:
        cfg = yaml.safe_load(Path(specs_path).read_text(encoding="utf-8"))
    else:
        try:
            ref = resources.files("kernel_sol_opt.data").joinpath("gpu_specs.yaml")
            cfg = yaml.safe_load(ref.read_text(encoding="utf-8"))
        except Exception:
            cfg = yaml.safe_load(PACKAGE_DATA_SPECS.read_text(encoding="utf-8"))
    if overlay_path:
        ov = yaml.safe_load(Path(overlay_path).read_text(encoding="utf-8"))
        if isinstance(ov, dict):
            cfg = _deep_merge(cfg, ov)
    return cfg


def peak_tflops(gpu: dict[str, Any], precision: str, practical: bool = False) -> float:
    p = str(precision or "bf16").lower()
    if practical:
        mapping = {
            "bf16": gpu.get("bf16_tc_practical_tflops", gpu["bf16_tc_tflops"]),
            "fp8": gpu.get("fp8_tc_practical_tflops", gpu["fp8_tc_tflops"]),
            "fp32_simt": gpu.get("fp32_simt_practical_tflops", gpu["fp32_simt_tflops"]),
        }
    else:
        mapping = {
            "bf16": gpu["bf16_tc_tflops"],
            "fp8": gpu["fp8_tc_tflops"],
            "fp32_simt": gpu["fp32_simt_tflops"],
        }
    if p not in mapping:
        raise ValueError(f"Unsupported precision: {precision}")
    return float(mapping[p])


def hbm_bw_tb_s(gpu: dict[str, Any], practical: bool = False) -> float:
    if practical:
        return float(gpu.get("hbm_bw_practical_tb_s", gpu["hbm_bw_tb_s"]))
    return float(gpu["hbm_bw_tb_s"])


def comm_bw_gb_s(gpu: dict[str, Any], link: str, practical: bool = True) -> float:
    lk = str(link or "nvlink").lower()
    if lk == "nvlink":
        return float(gpu.get("nvlink_practical_gb_s", gpu["nvlink_uni_gb_s"]) if practical else gpu["nvlink_uni_gb_s"])
    return float(gpu.get("ib_practical_gb_s", gpu["ib_uni_gb_s"]) if practical else gpu["ib_uni_gb_s"])


def scale_theo_to_practical(item: dict[str, Any], gpu: dict[str, Any], sol_theo_pct: float) -> float:
    sub = str(item.get("op_subtype", "")).lower()
    prec = str(item.get("precision", "bf16")).lower()
    if "hbm" in sub or "norm" in sub or "head_vjp" in sub:
        theo = hbm_bw_tb_s(gpu, practical=False)
        prac = hbm_bw_tb_s(gpu, practical=True)
    else:
        p = "fp8" if ("fp8" in sub or prec == "fp8") else ("fp32_simt" if ("fp32" in sub or prec == "fp32_simt") else "bf16")
        theo = peak_tflops(gpu, p, practical=False)
        prac = peak_tflops(gpu, p, practical=True)
    return sol_theo_pct * (theo / prac) if prac > 0 else sol_theo_pct


def _compute_2d_unfused_time_us(
    item: dict[str, Any],
    gpu: dict[str, Any],
    precision: str,
    t_floor: float,
    num_launches: int,
    t_math_prac: float,
    t_hbm_prac: float,
    t_sol_prac: float,
    bytes_fused: float,
) -> float | None:
    """Resolve pre-hoc 2D Unfused analytical time (strictly independent of measured latency).

    Priority: explicit `t_unfused_us` -> `sub_kernels` sum -> `bytes_unfused` (> `bytes_fused`).
    """
    raw_t = item.get("t_unfused_us")
    if raw_t is not None and float(raw_t) > 0.0:
        return float(raw_t)

    bw_prac = hbm_bw_tb_s(gpu, practical=True)
    simple_floor = float(gpu["latency_floor_us"]["simple"])

    sub_kernels = item.get("sub_kernels")
    if isinstance(sub_kernels, list) and sub_kernels:
        total_us = 0.0
        for sk in sub_kernels:
            if not isinstance(sk, dict):
                continue
            sk_prec = str(sk.get("precision", precision))
            sk_fcls = str(sk.get("latency_floor_class", "simple"))
            sk_floor = (
                float(sk["t_floor_us"])
                if sk.get("t_floor_us") is not None and float(sk["t_floor_us"]) > 0.0
                else float(gpu["latency_floor_us"].get(sk_fcls, simple_floor))
            )
            sk_flops = float(sk.get("flops", 0.0) or 0.0)
            sk_bytes = float(sk.get("bytes", sk.get("bytes_fused", 0.0)) or 0.0)
            sk_math = sk_flops / (peak_tflops(gpu, sk_prec, practical=True) * 1e6) if sk_flops > 0.0 else 0.0
            sk_hbm = sk_bytes / (bw_prac * 1e6) if sk_bytes > 0.0 else 0.0
            total_us += max(sk_floor, sk_math, sk_hbm)
        if total_us > 0.0:
            return total_us

    raw_bytes_u = item.get("bytes_unfused")
    if raw_bytes_u is not None and float(raw_bytes_u) > bytes_fused and bw_prac > 0.0:
        bytes_u = float(raw_bytes_u)
        extra_launches = max(0, int(item.get("unfused_num_launches", num_launches) or num_launches) - num_launches)
        extra_floor = extra_launches * simple_floor
        if t_hbm_prac >= t_math_prac:
            return max(t_floor + extra_floor, bytes_u / (bw_prac * 1e6))
        # Compute-bound kernel with extra unfused intermediate HBM traffic serialized outside compute
        return t_sol_prac + ((bytes_u - bytes_fused) / (bw_prac * 1e6)) + extra_floor

    return None


def compute_item_sol(item: dict[str, Any], gpu: dict[str, Any], lat_override_us: float | None = None) -> dict[str, float | None]:
    """Compute theoretical, practical, and pre-hoc Unfused SOL metrics from raw FLOPs / bytes / comm_bytes."""
    lat_us = float(lat_override_us if lat_override_us is not None else item.get("lat_cur_us", 0.0))
    cat = str(item.get("category", "single_2d"))
    precision = str(item.get("precision", "bf16"))
    floor_cls = str(item.get("latency_floor_class", "simple"))
    base_floor = float(gpu["latency_floor_us"].get(floor_cls, gpu["latency_floor_us"]["simple"]))
    num_launches = max(1, int(item.get("num_launches", 1) or 1))
    explicit_floor = item.get("small_m_floor_us")
    t_floor = float(explicit_floor) if (explicit_floor is not None and float(explicit_floor) > 0) else base_floor * num_launches

    out: dict[str, float | None] = {
        "sol_theo_pct": None,
        "sol_practical_pct": None,
        "unfused_sol_pct": None,
        "fusion_gap_pct": None,
        "ratio_vs_practical_overlap": None,
        "ratio_vs_theo_floor": None,
        "t_floor_us": t_floor,
    }

    flops = float(item.get("flops", 0.0))
    bytes_fused = float(item.get("bytes_fused", item.get("bytes", 0.0)))

    if cat == "comm_3d":
        link = str(item.get("comm_link", "nvlink"))
        t_local_prac = item.get("t_local_us")
        t_comm_prac = item.get("t_comm_us")
        t_local_theo = item.get("t_local_theo_us")
        t_comm_theo = item.get("t_comm_theo_us")

        if item.get("comm_bytes"):
            cb = float(item["comm_bytes"])
            if t_comm_prac is None:
                t_comm_prac = cb / (comm_bw_gb_s(gpu, link, practical=True) * 1e3)
            if t_comm_theo is None:
                t_comm_theo = cb / (comm_bw_gb_s(gpu, link, practical=False) * 1e3)

        if flops > 0 or bytes_fused > 0:
            if t_local_prac is None:
                t_math_p = flops / (peak_tflops(gpu, precision, practical=True) * 1e6) if flops > 0 else 0.0
                t_hbm_p = bytes_fused / (hbm_bw_tb_s(gpu, practical=True) * 1e6) if bytes_fused > 0 else 0.0
                t_local_prac = max(t_math_p, t_hbm_p)
            if t_local_theo is None:
                t_math_t = flops / (peak_tflops(gpu, precision, practical=False) * 1e6) if flops > 0 else 0.0
                t_hbm_t = bytes_fused / (hbm_bw_tb_s(gpu, practical=False) * 1e6) if bytes_fused > 0 else 0.0
                t_local_theo = max(t_math_t, t_hbm_t)

        if t_local_prac is not None and t_comm_prac is not None:
            t_loc_f = float(t_local_prac)
            t_com_f = float(t_comm_prac)
            t_ideal_prac = max(t_floor, t_loc_f, t_com_f)
            if lat_us > 0 and t_ideal_prac > 0:
                out["ratio_vs_practical_overlap"] = lat_us / t_ideal_prac
            # SOLAR pre-hoc 3D Unfused (zero-overlap serial) SOL: T_ideal / max(T_floor, T_local + T_comm)
            if t_loc_f > 0.0 and t_com_f > 0.0:
                t_serial = max(t_floor, t_loc_f + t_com_f)
                if t_serial > t_ideal_prac:
                    u_pct = (t_ideal_prac / t_serial) * 100.0
                    out["unfused_sol_pct"] = u_pct
                    out["fusion_gap_pct"] = max(0.0, 100.0 - u_pct)

        if lat_us <= 0:
            return out

        # B4: Theoretical floor NEVER uses conservative practical bandwidth (e.g. 450 GB/s on 900 GB/s NVLink5).
        t_emp = item.get("t_floor_empirical_us")
        if t_emp is not None and float(t_emp) > 0:
            out["ratio_vs_theo_floor"] = lat_us / float(t_emp)
        elif t_local_theo is not None and t_comm_theo is not None:
            t_ideal_theo = max(float(t_local_theo), float(t_comm_theo))
            if t_ideal_theo > 0:
                out["ratio_vs_theo_floor"] = lat_us / t_ideal_theo
        return out

    if flops > 0 or bytes_fused > 0:
        # F5: Theoretical SOL excludes `t_floor` so fast kernels (<15 us) don't false-trigger >100.5%.
        t_math_theo = flops / (peak_tflops(gpu, precision, practical=False) * 1e6) if flops > 0 else 0.0
        t_hbm_theo = bytes_fused / (hbm_bw_tb_s(gpu, practical=False) * 1e6) if bytes_fused > 0 else 0.0
        t_sol_theo = max(t_math_theo, t_hbm_theo)

        t_math_prac = flops / (peak_tflops(gpu, precision, practical=True) * 1e6) if flops > 0 else 0.0
        t_hbm_prac = bytes_fused / (hbm_bw_tb_s(gpu, practical=True) * 1e6) if bytes_fused > 0 else 0.0
        t_sol_prac = max(t_floor, t_math_prac, t_hbm_prac)

        if lat_us > 0:
            if t_sol_theo > 0:
                out["sol_theo_pct"] = (t_sol_theo / lat_us) * 100.0
            if t_sol_prac > 0:
                out["sol_practical_pct"] = (t_sol_prac / lat_us) * 100.0

        if t_sol_prac > 0:
            t_unfused_us = _compute_2d_unfused_time_us(
                item, gpu, precision, t_floor, num_launches, t_math_prac, t_hbm_prac, t_sol_prac, bytes_fused
            )
            if t_unfused_us is not None and t_unfused_us > t_sol_prac:
                u_pct = (t_sol_prac / t_unfused_us) * 100.0
                out["unfused_sol_pct"] = u_pct
                out["fusion_gap_pct"] = max(0.0, 100.0 - u_pct)
    return out


def evaluate_spec(spec: dict[str, Any], gpu_specs_cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a standalone operator YAML spec (`kso sol --spec <op.yaml>`)."""
    gpu_key = str(spec["gpu"]).lower()
    if gpu_key not in gpu_specs_cfg["gpus"]:
        raise KeyError(f"Unknown GPU '{gpu_key}'. Available: {list(gpu_specs_cfg['gpus'])}")
    gpu = gpu_specs_cfg["gpus"][gpu_key]
    thresholds = gpu_specs_cfg["stopping_thresholds"]
    phys_prac_line = float(thresholds.get("physical_sol_practical_pct", 92.0))
    fusion_trigger = float(thresholds.get("fusion_gap_trigger_pct", 15.0))
    cat = str(spec.get("category", "single_2d"))
    precision = str(spec.get("precision", "bf16"))
    floor_cls = str(spec.get("latency_floor_class", "simple"))
    comm_mode = str(spec.get("comm_mode", "ce_sharp")).lower()

    results = []
    for bucket in spec.get("buckets", []):
        item = {
            **bucket,
            "category": cat,
            "precision": precision,
            "latency_floor_class": floor_cls,
            "comm_mode": comm_mode,
        }
        m = compute_item_sol(item, gpu)
        fgap = m["fusion_gap_pct"]
        row: dict[str, Any] = {
            "name": bucket.get("name", "bucket"),
            "lat_us": float(bucket.get("lat_cur_us", 0.0)),
            **m,
            "fusion_priority": bool(fgap is not None and fgap >= fusion_trigger),
        }
        if cat == "comm_3d":
            target_r = float(
                thresholds["comm_hybrid"]["max_ratio_sm_only"]
                if comm_mode == "sm_only"
                else thresholds["comm_hybrid"]["max_ratio_ce_sharp"]
            )
            r = m["ratio_vs_practical_overlap"]
            row["target_ratio"] = target_r
            row["meets_sol"] = bool(r is not None and r <= target_r)
        else:
            sp = m["sol_practical_pct"]
            row["target_practical_pct"] = phys_prac_line
            row["meets_sol"] = bool(sp is not None and sp >= phys_prac_line)
        results.append(row)

    return {
        "op": spec.get("op", "unknown"),
        "gpu": gpu_key,
        "category": cat,
        "precision": precision,
        "fusion_gap_trigger_pct": fusion_trigger,
        "buckets": results,
    }

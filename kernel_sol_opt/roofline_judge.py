#!/usr/bin/env python3
"""看图自判闭环裁判（v5：过 SOTA 禁停 + 强制 nsys/ncu Profiler 冲顶物理光速墙）。

核心铁律：
1. 到达开源 SOTA 绝不能停手！凡在 2D/3D Roofline 图上肉眼可见悬在半空（2D/多核 <90% 实卡物理光速、
   3D 通信重叠 >1.03x 理想底、或小批未贴近硬件延迟底），即便已远超开源 SOTA，一律判 PROFILE_DEEP_DIVE
   （exit code 2 拒停），强制开 nsys / ncu Profiler 抓取硬件火焰图与底层瓶颈继续深挖。
2. 唯一合法停手条件（exit code 0，满足其一且 0 REGRESSION）：
   - STOP_PHYSICAL_SOL：真正贴紧物理光速（2D/多核 >=90% 实卡物理底，或 3D <=1.03x 理想底）且附本轮 ncu/nsys 实证；
   - STOP_PHYSICAL_WALL：提供真实 ncu/nsys 硬件剖析报告（profiler_used=true + 含 ncu/nsys 指标与路径的 profiler_evidence）
     + 连续 2 轮不同瓶颈路线净收益 <1.5% + 独立 Judge 签字确认已达不可压缩物理底（judge_signed=true）。
3. 自动串联历史 round_*.json 画出 2D/3D 多轮爬坡轨迹并自动同步至 live_rounds/<window_tag>/。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GPU_SPECS = ROOT_DIR / "hardware" / "gpu_specs.yaml"
LIVE_ROUNDS_ROOT = Path(os.environ.get("KERNEL_SOL_LIVE_DIR", str(Path.cwd() / "runs" / "live_rounds")))
CHROME_PATH = os.environ.get("KERNEL_SOL_CHROME_PATH", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PW_NODE_PATH = os.environ.get("KERNEL_SOL_PW_NODE_PATH", "")

# Flat color palette (strictly NO green)
SERIES_COLORS = ["#534AB7", "#D85A30", "#185FA5", "#D4537E", "#D97706", "#6B6A66"]


def _extract_profiler_evidence(item: dict[str, Any]) -> tuple[bool, str, str]:
    """核验本轮是否真正使用了 ncu / nsys Profiler 并附硬件瓶颈证据。"""
    tool = str(item.get("profiler_tool", "")).strip().lower()
    ev = str(item.get("profiler_evidence") or item.get("ncu_evidence") or "").strip()
    used_flag = bool(item.get("profiler_used", False))
    mentions_prof = any(k in (tool + " " + ev.lower()) for k in ("ncu", "nsys", "nsight", "compute-sanitizer"))
    has_valid_ev = (used_flag or mentions_prof) and mentions_prof and len(ev) >= 16
    return has_valid_ev, (tool or ("ncu/nsys" if mentions_prof else "none")), ev


def _judge_beyond_sota_profiler(
    item: dict[str, Any],
    milestone_msg: str,
    speedup: float,
    stalled: bool,
    at_physical_sol: bool,
    phys_msg: str,
) -> dict[str, Any]:
    """v5 核心铁律：过 SOTA 绝不停手！必须靠 nsys/ncu Profiler 推至物理光速或物理墙铁证。"""
    has_prof, prof_tool, prof_ev = _extract_profiler_evidence(item)
    has_judge = bool(item.get("judge_signed", False))

    if at_physical_sol:
        if has_prof:
            return {
                "status": "STOP_PHYSICAL_SOL",
                "reason": f"已贴紧 Roofline 物理光速（{phys_msg}；Profiler[{prof_tool}]已核: {prof_ev[:100]}），正式封顶",
                "speedup": speedup,
            }
        return {
            "status": "PROFILE_DEEP_DIVE",
            "reason": (
                f"已逼近物理光速（{phys_msg}），但缺本轮 ncu/nsys 硬件验证证据"
                f"（需填 profiler_used=true, profiler_tool, profiler_evidence），补采确认零残余气泡后封顶"
            ),
            "speedup": speedup,
        }

    if stalled and has_prof and has_judge:
        return {
            "status": "STOP_PHYSICAL_WALL",
            "reason": f"Profiler[{prof_tool}] 铁证+独立 Judge 签字撞不可压缩物理墙（{milestone_msg}；证据: {prof_ev}）",
            "speedup": speedup,
        }

    if not has_prof:
        return {
            "status": "PROFILE_DEEP_DIVE",
            "reason": (
                f"到达 SOTA 绝不能停（{milestone_msg}），肉眼可见仍在 Roofline 半空！"
                f"必须立刻开 ncu / nsys Profiler 抓硬件指标并针对第一瓶颈继续深挖！"
            ),
            "speedup": speedup,
        }

    if stalled and not has_judge:
        return {
            "status": "PROFILE_DEEP_DIVE",
            "reason": (
                f"虽连续 2 轮 <1.5% 且已有 Profiler[{prof_tool}] 证据（{milestone_msg}），"
                f"但缺独立 Judge 核查 ncu/nsys 报告并签字(judge_signed=true)，拒绝停手"
            ),
            "speedup": speedup,
        }

    return {
        "status": "PROFILE_DEEP_DIVE",
        "reason": (
            f"已过 SOTA 里程碑（{milestone_msg}）但仍未贴紧 Roofline 物理光速，"
            f"继续按 Profiler[{prof_tool}] 定位的头号硬件瓶颈深挖下一轮！"
        ),
        "speedup": speedup,
    }


def _met_sota_line(it: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    cat = it.get("category", "single_2d")
    if cat == "comm_3d":
        r = it.get("ratio_vs_ideal_overlap")
        return r is not None and float(r) <= float(thresholds["comm_hybrid"]["max_ratio_vs_ideal_overlap"])
    track = it.get("track", "forward_0ulp")
    max_tax = 1.05 if track == "forward_0ulp" else 1.00
    oss_ratio = it.get("ratio_vs_oss_sota")
    oss_ok = True if oss_ratio is None else (float(oss_ratio) <= max_tax)
    if it.get("small_m_latency", False):
        return oss_ratio is not None and float(oss_ratio) <= max_tax
    return float(it.get("sol_cur_pct", 0.0)) >= float(it.get("stop_pct", 65.0)) and oss_ok


def judge_item(
    item: dict[str, Any],
    thresholds: dict[str, Any],
    prev_met_sota: bool = False,
    last_gain_pct: float | None = None,
) -> dict[str, Any]:
    cat = item.get("category", "single_2d")
    track = item.get("track", "forward_0ulp")
    lat_base = float(item.get("lat_base_us", 0.0))
    lat_cur = float(item.get("lat_cur_us", 0.0))
    speedup = (lat_base / lat_cur) if (lat_base > 0 and lat_cur > 0) else float(item.get("speedup", 1.0))
    recent = [float(x) for x in item.get("recent_round_gains_pct", [])]
    if last_gain_pct is None and recent:
        last_gain_pct = recent[-1]
    stalled = len(recent) >= 2 and all(g < 1.5 for g in recent[-2:])
    has_prof, prof_tool, prof_ev = _extract_profiler_evidence(item)
    has_judge = bool(item.get("judge_signed", False))

    if speedup < 0.97:
        return {
            "status": "REGRESSION",
            "reason": f"实测回退 {speedup:.2f}x（{lat_base:.1f}->{lat_cur:.1f}us），合入前必须先修或加卡型/阈值门控",
            "speedup": speedup,
        }

    if cat == "comm_3d":
        ratio = item.get("ratio_vs_ideal_overlap")
        if ratio is None:
            return {
                "status": "OPEN",
                "reason": "尚未开多卡实测 3D 通信重叠（需开多卡实测并上 nsys/ncu 压至 <=1.03x 或物理墙）",
                "speedup": speedup,
            }
        ratio = float(ratio)
        max_r = float(thresholds["comm_hybrid"]["max_ratio_vs_ideal_overlap"])
        if ratio <= 1.03:
            return _judge_beyond_sota_profiler(
                item, f"3D 重叠 {ratio:.3f}x", speedup, stalled, True, f"3D 重叠 {ratio:.3f}x <= 1.03x 几乎全隐藏"
            )
        if ratio <= max_r:
            return _judge_beyond_sota_profiler(
                item, f"已过 3D 常规线 {ratio:.3f}x <= {max_r:.2f}x，但距全隐藏(<=1.03x)仍有 {(ratio-1.0)*100:.1f}%",
                speedup, stalled, False, ""
            )
        if stalled and has_prof and has_judge:
            return {
                "status": "STOP_PHYSICAL_WALL",
                "reason": f"Profiler[{prof_tool}] 铁证+独立 Judge 签字撞 3D 物理墙（{ratio:.2f}x，证据: {prof_ev}）",
                "speedup": speedup,
            }
        return {
            "status": "OPEN" if not has_prof else "PROFILE_DEEP_DIVE",
            "reason": f"3D 重叠 {ratio:.2f}x > {max_r:.2f}x 且未贴近物理底，必须用 nsys/ncu 查空泡与 SM 争用继续深挖",
            "speedup": speedup,
        }

    sol_cur = float(item.get("sol_cur_pct", 0.0))
    stop_pct = float(item.get("stop_pct", 65.0))
    phys_sol_line = float(item.get("physical_sol_pct", 90.0))
    oss_ratio = item.get("ratio_vs_oss_sota")
    max_tax = 1.05 if track == "forward_0ulp" else 1.00
    oss_ok = True if oss_ratio is None else (float(oss_ratio) <= max_tax)

    if item.get("small_m_latency", False):
        if stalled and has_prof and has_judge:
            return {
                "status": "STOP_PHYSICAL_WALL",
                "reason": f"小批经 Profiler[{prof_tool}] 证明已触硬件启动/延迟底且独立 Judge 签字（证据: {prof_ev}）",
                "speedup": speedup,
            }
        ms = f"小批对开源 {float(oss_ratio):.2f}x" if oss_ratio is not None else "小批延迟"
        return _judge_beyond_sota_profiler(
            item, f"{ms}，但肉眼可见仍远未贴 Roofline 边", speedup, stalled, False, ""
        )

    if sol_cur >= phys_sol_line and oss_ok:
        return _judge_beyond_sota_profiler(
            item, f"SOL {sol_cur:.1f}%", speedup, stalled, True, f"实测 SOL {sol_cur:.1f}% >= {phys_sol_line:.0f}% 物理光速线"
        )

    if sol_cur >= stop_pct and oss_ok:
        return _judge_beyond_sota_profiler(
            item, f"已过 SOTA 线(SOL {sol_cur:.1f}% >= {stop_pct:.0f}%)，但距 Roofline 屋顶仍差 {max(0.0, phys_sol_line - sol_cur):.1f}%",
            speedup, stalled, False, ""
        )

    if stalled and has_prof and has_judge:
        return {
            "status": "STOP_PHYSICAL_WALL",
            "reason": f"Profiler[{prof_tool}] 铁证+独立 Judge 签字撞物理墙（SOL {sol_cur:.1f}%，证据: {prof_ev}）",
            "speedup": speedup,
        }

    gap = max(0.0, phys_sol_line - sol_cur)
    extra = "" if oss_ok else f" 且落后开源 ({float(oss_ratio):.2f}x > {max_tax:.2f}x)"
    prof_hint = "（缺 ncu/nsys 报告，必须先开 Profiler 定硬件瓶颈！）" if not has_prof else f"（已采 {prof_tool}，继续攻第一瓶颈！）"
    return {
        "status": "OPEN",
        "reason": f"在 Roofline 半空（SOL {sol_cur:.1f}%，距 90% 物理光速差 {gap:.1f}%{extra}）{prof_hint}",
        "speedup": speedup,
    }


def infer_window_tag(data: dict[str, Any], targets_path: str | None) -> str:
    if data.get("window_tag"):
        return str(data["window_tag"])
    if targets_path:
        m = re.search(r"targets_([a-z0-9_]+)\.json", Path(targets_path).name)
        if m:
            return m.group(1)
    gpu = str(data.get("gpu", "unknown")).lower()
    has_3d = any(it.get("category") == "comm_3d" for it in data.get("items", []))
    fam = "bw" if gpu in ("b200", "gb300", "b300") else ("hp" if gpu in ("h20", "h100", "h100_sxm") else gpu)
    return f"{fam}_{'3d' if has_3d else '2d'}"


def load_round_history(
    cur_data: dict[str, Any],
    input_path: Path,
    live_dir: Path,
    history_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect historical round JSONs for the same gpu, sorted by round number, ending with cur_data."""
    cur_gpu = cur_data.get("gpu")
    cur_round = int(cur_data.get("round", 1))
    by_round: dict[int, dict[str, Any]] = {}

    search_dirs: list[Path] = []
    for d in (history_dir, input_path.parent, live_dir):
        if d and d.exists() and d not in search_dirs:
            search_dirs.append(d)

    for d in search_dirs:
        for fp in sorted(d.glob("*.json")):
            if fp.resolve() == input_path.resolve():
                continue
            if fp.name.endswith("_loop_judge.json") or fp.name.startswith("targets_"):
                continue
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(obj, dict) or obj.get("gpu") != cur_gpu or "items" not in obj:
                continue
            rn = int(obj.get("round", 0))
            if 0 < rn < cur_round:
                by_round[rn] = obj

    by_round[cur_round] = cur_data
    return [by_round[r] for r in sorted(by_round.keys())]


def _item_key(it: dict[str, Any]) -> str:
    return str(it.get("id") or it.get("name"))


def build_trajectories(
    history: list[dict[str, Any]],
    judged: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """For each item key, build R0(baseline) -> R1 -> ... -> Rcur points."""
    trajs: dict[str, list[dict[str, Any]]] = {}
    for row in judged:
        it = row["item"]
        k = _item_key(it)
        cat = it.get("category", "single_2d")
        pts: list[dict[str, Any]] = []

        # R0 baseline derived from earliest seen round (or current)
        first_it = it
        for h in history:
            for hit in h.get("items", []):
                if _item_key(hit) == k:
                    first_it = hit
                    break
            else:
                continue
            break

        if cat == "comm_3d":
            r0_ratio = first_it.get("ratio_base_vs_ideal")
            if r0_ratio is None:
                # Derive baseline ratio if speedup & cur ratio exist
                cur_r = first_it.get("ratio_vs_ideal_overlap")
                lb = float(first_it.get("lat_base_us", 0.0))
                lc = float(first_it.get("lat_cur_us", 0.0))
                if cur_r is not None and lb > 0 and lc > 0:
                    r0_ratio = float(cur_r) * (lb / lc)
                elif cur_r is not None:
                    r0_ratio = float(cur_r) * max(1.0, float(first_it.get("speedup", 1.0)))
            pts.append({
                "round": 0,
                "label": "R0",
                "ratio": float(r0_ratio) if r0_ratio is not None else None,
                "x": first_it.get("x_old", first_it.get("x")),
                "y": first_it.get("y_old", first_it.get("y")),
                "z": first_it.get("z_old"),
            })
        else:
            ai0 = float(first_it.get("ai_old", first_it.get("ai", 10.0)))
            tf0 = float(first_it.get("tf_old", first_it.get("tf_new", 10.0)))
            sol0 = first_it.get("sol_base_pct")
            if sol0 is None:
                cur_sol = float(first_it.get("sol_cur_pct", 0.0))
                tf_c = float(first_it.get("tf_new", tf0))
                if tf_c > 0 and tf0 > 0 and cur_sol > 0:
                    sol0 = cur_sol * (tf0 / tf_c)
                else:
                    lb = float(first_it.get("lat_base_us", 0.0))
                    lc = float(first_it.get("lat_cur_us", 0.0))
                    sol0 = cur_sol * (lc / lb) if (lb > 0 and lc > 0 and cur_sol > 0) else cur_sol
            pts.append({"round": 0, "label": "R0", "ai": ai0, "tf": tf0, "sol": float(sol0)})

        for h in history:
            rn = int(h.get("round", 1))
            for hit in h.get("items", []):
                if _item_key(hit) == k:
                    if cat == "comm_3d":
                        rv = hit.get("ratio_vs_ideal_overlap")
                        pts.append({
                            "round": rn,
                            "label": f"R{rn}",
                            "ratio": float(rv) if rv is not None else None,
                            "x": hit.get("x"),
                            "y": hit.get("y"),
                            "z": hit.get("z"),
                        })
                    else:
                        ai_v = float(hit.get("ai_new", hit.get("ai", first_it.get("ai_old", 10.0))))
                        tf_v = float(hit.get("tf_new", hit.get("tf_old", 10.0)))
                        sol_v = float(hit.get("sol_cur_pct", 0.0))
                        pts.append({"round": rn, "label": f"R{rn}", "ai": ai_v, "tf": tf_v, "sol": sol_v})
                    break

        trajs[k] = pts
    return trajs


def _auto_3d_coords(idx: int, total: int, it: dict[str, Any], ratio: float | None) -> tuple[float, float, float]:
    """Map a comm_3d item into normalized [0..1]^3 under the 3-face roof canopy."""
    x_def = 0.34 + 0.44 * ((idx + 0.5) / max(1, total))
    y_def = 0.24 + 0.34 * ((idx % 2) * 0.7 + 0.15)
    x = float(it.get("x") if it.get("x") is not None else x_def)
    y = float(it.get("y") if it.get("y") is not None else y_def)
    # Roof height at (x, y) for xR=0.42, yR=0.45, zT=0.88
    z_hbm = 0.08 + (0.88 - 0.08) * min(1.0, x / 0.42)
    z_comm = 0.06 + (0.88 - 0.06) * min(1.0, y / 0.45)
    z_roof = min(0.88, z_hbm, z_comm)
    if it.get("z") is not None:
        z = float(it["z"])
    elif ratio is not None and ratio > 0:
        # ratio=1.0 -> near roof (0.96*z_roof); ratio=1.15 -> 0.85*z_roof; ratio=2.0 -> 0.48*z_roof
        eff = max(0.18, min(0.96, 1.0 / max(1.0, ratio)))
        z = max(0.08, z_roof * eff)
    else:
        z = max(0.14, z_roof * 0.42)
    return (round(x, 3), round(y, 3), round(z, 3))


def _build_2d_section(
    gpu_spec: dict[str, Any],
    items_2d: list[dict[str, Any]],
    trajs: dict[str, list[dict[str, Any]]],
    rounds_all: list[int],
) -> str:
    if not items_2d:
        return ""
    bw = float(gpu_spec["hbm_bw_tb_s"])
    bf16 = float(gpu_spec["bf16_tc_tflops"])
    fp8 = float(gpu_spec["fp8_tc_tflops"])

    # --- Panel A: 2D Roofline with multi-round polyline trajectory ---
    L, R, T, B = 58, 536, 22, 276
    ai_min, ai_max = 0.4, 10000.0
    tf_min, tf_max = 1.5, max(fp8 * 1.45, 420.0)

    def sx(ai: float) -> float:
        a = max(ai_min, min(ai_max, ai))
        return L + (math.log10(a) - math.log10(ai_min)) / (math.log10(ai_max) - math.log10(ai_min)) * (R - L)

    def sy(tf: float) -> float:
        t = max(tf_min, min(tf_max, tf))
        return B - (math.log10(t) - math.log10(tf_min)) / (math.log10(tf_max) - math.log10(tf_min)) * (B - T)

    ridge_bf = bf16 / bw
    ridge_fp = fp8 / bw
    ai_start = max(ai_min, tf_min / bw)

    svg_a = [
        '<svg viewBox="0 0 560 310" xmlns="http://www.w3.org/2000/svg" class="chart-svg">',
        '<defs>',
        '<marker id="a-open" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M1.5 2 L8.5 5 L1.5 8" fill="none" stroke="#534AB7" stroke-width="1.8" stroke-linecap="round"/></marker>',
        '<marker id="a-stop" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M1.5 2 L8.5 5 L1.5 8" fill="none" stroke="#185FA5" stroke-width="1.8" stroke-linecap="round"/></marker>',
        '<marker id="a-reg" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M1.5 2 L8.5 5 L1.5 8" fill="none" stroke="#D85A30" stroke-width="1.8" stroke-linecap="round"/></marker>',
        '</defs>',
        f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="#888780" stroke-width="1.2"/>',
        f'<line x1="{L}" y1="{T}" x2="{L}" y2="{B}" stroke="#888780" stroke-width="1.2"/>',
        f'<polyline points="{sx(ridge_bf):.1f},{sy(bf16):.1f} {sx(ridge_fp):.1f},{sy(fp8):.1f} {R},{sy(fp8):.1f}" fill="none" stroke="#D85A30" stroke-width="1.7" stroke-dasharray="5 4"/>',
        f'<polyline points="{sx(ai_start):.1f},{sy(ai_start*bw):.1f} {sx(ridge_bf):.1f},{sy(bf16):.1f} {R},{sy(bf16):.1f}" fill="none" stroke="#534AB7" stroke-width="1.9"/>',
        f'<text x="{R-4}" y="{sy(fp8)-6:.1f}" font-size="10" fill="#993C1D" text-anchor="end">FP8 {fp8:,.0f} TF/s</text>',
        f'<text x="{R-4}" y="{sy(bf16)-6:.1f}" font-size="10" fill="#3C3489" text-anchor="end">BF16 {bf16:,.0f} TF/s</text>',
        f'<text x="{(L+R)/2:.1f}" y="{B+24}" font-size="10.5" fill="#444441" text-anchor="middle">2D Roofline 实时轨迹（空心灰=R0 · 折线=逐轮爬坡 · 蓝STOP / 紫OPEN / 橙回退）</text>',
    ]

    placed: list[tuple[float, float]] = []
    for row in items_2d:
        it = row["item"]
        j = row["judge"]
        k = _item_key(it)
        pts = trajs.get(k, [])
        st = j["status"]
        col = "#D85A30" if st == "REGRESSION" else ("#185FA5" if st.startswith("STOP") else "#534AB7")
        mk = "a-reg" if st == "REGRESSION" else ("a-stop" if st.startswith("STOP") else "a-open")
        coords = [(sx(p["ai"]), sy(p["tf"])) for p in pts]
        if len(coords) >= 2:
            # Polyline for intermediate segments
            if len(coords) > 2:
                mid_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords[:-1])
                svg_a.append(f'<polyline points="{mid_str}" fill="none" stroke="{col}" stroke-width="1.6" stroke-opacity="0.7"/>')
            x1, y1 = coords[-2]
            x2, y2 = coords[-1]
            dist = math.hypot(x2 - x1, y2 - y1)
            if dist > 6:
                ax1 = x1 + (x2 - x1) / dist * 4
                ay1 = y1 + (y2 - y1) / dist * 4
                ax2 = x2 - (x2 - x1) / dist * 7
                ay2 = y2 - (y2 - y1) / dist * 7
                svg_a.append(f'<line x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" stroke="{col}" stroke-width="2" marker-end="url(#{mk})"/>')
            # R0 hollow circle
            svg_a.append(f'<circle cx="{coords[0][0]:.1f}" cy="{coords[0][1]:.1f}" r="3.8" fill="#FFFFFF" stroke="#6B6A66" stroke-width="1.3" stroke-dasharray="2 1.5"/>')
            # Intermediate round dots
            for mx, my in coords[1:-1]:
                svg_a.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3" fill="{col}" fill-opacity="0.65"/>')
        x_end, y_end = coords[-1] if coords else (sx(10), sy(10))
        svg_a.append(f'<circle cx="{x_end:.1f}" cy="{y_end:.1f}" r="5" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')
        short_n = it["name"][:18]
        lbl = f'{short_n} {it.get("sol_cur_pct", 0):.0f}%'
        anc = "end" if x_end > 410 else "start"
        dx = -8 if x_end > 410 else 8
        ly = max(32.0, min(264.0, y_end + 3.0))
        for px, py in placed:
            if abs((x_end + dx) - px) < 130 and abs(ly - py) < 14:
                ly = py + 15.0
        placed.append((x_end + dx, ly))
        svg_a.append(f'<text x="{x_end+dx:.1f}" y="{ly:.1f}" font-size="9.8" font-weight="500" fill="{col}" text-anchor="{anc}">{lbl}</text>')
    svg_a.append("</svg>")

    # --- Panel B: Multi-round SOL% Trend Line Chart ---
    TL, TR, TT, TB = 46, 332, 24, 248
    max_r = max(rounds_all + [1])
    stop_lines = sorted({float(r["item"].get("stop_pct", 65.0)) for r in items_2d})
    y_max = max(100.0, max((float(p["sol"]) for r in items_2d for p in trajs.get(_item_key(r["item"]), [])), default=80.0) + 8.0)

    def tx(rn: int) -> float:
        return TL + (rn / max(1, max_r)) * (TR - TL)

    def ty(val: float) -> float:
        v = max(0.0, min(y_max, val))
        return TB - (v / y_max) * (TB - TT)

    svg_b = [
        '<svg viewBox="0 0 360 310" xmlns="http://www.w3.org/2000/svg" class="chart-svg">',
        f'<line x1="{TL}" y1="{TB}" x2="{TR}" y2="{TB}" stroke="#888780" stroke-width="1.2"/>',
        f'<line x1="{TL}" y1="{TT}" x2="{TL}" y2="{TB}" stroke="#888780" stroke-width="1.2"/>',
    ]
    for ytick in (0, 25, 50, 75, 100):
        yy = ty(ytick)
        svg_b.append(f'<line x1="{TL}" y1="{yy:.1f}" x2="{TR}" y2="{yy:.1f}" stroke="#ECEAE4" stroke-width="0.9"/>')
        svg_b.append(f'<text x="{TL-6}" y="{yy+3:.1f}" font-size="9.5" fill="#5F5E5A" text-anchor="end">{ytick}%</text>')
    for rn in sorted(set([0] + rounds_all)):
        xx = tx(rn)
        svg_b.append(f'<text x="{xx:.1f}" y="{TB+15}" font-size="9.8" fill="#5F5E5A" text-anchor="middle">R{rn}</text>')
    # Draw primary stop threshold dashed line
    main_stop = stop_lines[0] if stop_lines else 65.0
    sy_stop = ty(main_stop)
    svg_b.append(f'<line x1="{TL}" y1="{sy_stop:.1f}" x2="{TR}" y2="{sy_stop:.1f}" stroke="#185FA5" stroke-width="1.3" stroke-dasharray="5 3"/>')
    svg_b.append(f'<text x="{TR}" y="{sy_stop-4:.1f}" font-size="9.2" fill="#0C447C" text-anchor="end">停手参考 {main_stop:.0f}%</text>')

    leg_items = []
    for idx, row in enumerate(items_2d):
        it = row["item"]
        k = _item_key(it)
        pts = trajs.get(k, [])
        col = SERIES_COLORS[idx % len(SERIES_COLORS)]
        if pts:
            pstr = " ".join(f"{tx(p['round']):.1f},{ty(p['sol']):.1f}" for p in pts)
            svg_b.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2.1"/>')
            for p in pts:
                svg_b.append(f'<circle cx="{tx(p["round"]):.1f}" cy="{ty(p["sol"]):.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')
            last = pts[-1]
            svg_b.append(f'<text x="{tx(last["round"])+5:.1f}" y="{ty(last["sol"])+3:.1f}" font-size="9.2" font-weight="600" fill="{col}">{last["sol"]:.0f}%</text>')
        leg_items.append(f'<span class="leg-item"><i style="background:{col}"></i>{it["name"][:14]}</span>')

    svg_b.append(f'<text x="{(TL+TR)/2:.1f}" y="{TB+33}" font-size="10.5" fill="#444441" text-anchor="middle">多轮 SOL% 实时爬坡趋势（看斜率判断是否到顶）</text>')
    svg_b.append("</svg>")

    return f"""
    <div class="grid-2d">
      <div class="panel">{''.join(svg_a)}</div>
      <div class="panel">{''.join(svg_b)}<div class="leg-row">{''.join(leg_items)}</div></div>
    </div>"""


def _build_3d_section(
    items_3d: list[dict[str, Any]],
    trajs: dict[str, list[dict[str, Any]]],
    rounds_all: list[int],
    max_ratio_stop: float,
) -> tuple[str, str]:
    """Return (html_block, webgl_script_block) for comm_3d items."""
    if not items_3d:
        return ("", "")

    # Build 3D WebGL scene payload
    gl_ops = []
    for idx, row in enumerate(items_3d):
        it = row["item"]
        j = row["judge"]
        k = _item_key(it)
        pts = trajs.get(k, [])
        st = j["status"]
        col = [0.85, 0.35, 0.19] if st == "REGRESSION" else ([0.09, 0.37, 0.65] if st.startswith("STOP") else [0.33, 0.29, 0.72])
        path_3d = []
        for p in pts:
            cx, cy, cz = _auto_3d_coords(idx, len(items_3d), {"x": p.get("x") or it.get("x"), "y": p.get("y") or it.get("y"), "z": p.get("z")}, p.get("ratio"))
            path_3d.append([cx, cy, cz])
        if not path_3d:
            cx, cy, cz = _auto_3d_coords(idx, len(items_3d), it, it.get("ratio_vs_ideal_overlap"))
            path_3d.append([cx, cy, cz])
        r_cur = it.get("ratio_vs_ideal_overlap")
        tag = f"{float(r_cur):.2f}x · {st}" if r_cur is not None else f"待实测 · {st}"
        gl_ops.append({
            "name": it["name"][:20],
            "tag": tag,
            "col": col,
            "path": path_3d,
        })

    # --- Panel D: Multi-round 3D overlap ratio convergence chart (lower -> <=1.15x STOP) ---
    TL, TR, TT, TB = 46, 332, 24, 248
    max_r = max(rounds_all + [1])
    ratios_vals = [float(p["ratio"]) for r in items_3d for p in trajs.get(_item_key(r["item"]), []) if p.get("ratio") is not None]
    y_min = 0.95
    y_max = max(1.8, (max(ratios_vals) + 0.15) if ratios_vals else 1.8)

    def tx(rn: int) -> float:
        return TL + (rn / max(1, max_r)) * (TR - TL)

    def ty(val: float) -> float:
        v = max(y_min, min(y_max, val))
        return TB - (v - y_min) / (y_max - y_min) * (TB - TT)

    svg_d = [
        '<svg viewBox="0 0 360 310" xmlns="http://www.w3.org/2000/svg" class="chart-svg">',
        f'<line x1="{TL}" y1="{TB}" x2="{TR}" y2="{TB}" stroke="#888780" stroke-width="1.2"/>',
        f'<line x1="{TL}" y1="{TT}" x2="{TL}" y2="{TB}" stroke="#888780" stroke-width="1.2"/>',
    ]
    for step in range(5):
        yv = y_min + step * (y_max - y_min) / 4.0
        yy = ty(yv)
        svg_d.append(f'<line x1="{TL}" y1="{yy:.1f}" x2="{TR}" y2="{yy:.1f}" stroke="#ECEAE4" stroke-width="0.9"/>')
        svg_d.append(f'<text x="{TL-6}" y="{yy+3:.1f}" font-size="9.5" fill="#5F5E5A" text-anchor="end">{yv:.2f}x</text>')
    for rn in sorted(set([0] + rounds_all)):
        xx = tx(rn)
        svg_d.append(f'<text x="{xx:.1f}" y="{TB+15}" font-size="9.8" fill="#5F5E5A" text-anchor="middle">R{rn}</text>')
    # 1.15x stop line
    y_stop = ty(max_ratio_stop)
    svg_d.append(f'<rect x="{TL}" y="{y_stop:.1f}" width="{TR-TL}" height="{TB-y_stop:.1f}" fill="#E6F1FB" fill-opacity="0.55"/>')
    svg_d.append(f'<line x1="{TL}" y1="{y_stop:.1f}" x2="{TR}" y2="{y_stop:.1f}" stroke="#185FA5" stroke-width="1.4" stroke-dasharray="5 3"/>')
    svg_d.append(f'<text x="{TR}" y="{y_stop-4:.1f}" font-size="9.4" font-weight="600" fill="#0C447C" text-anchor="end">达标停手线 ≤{max_ratio_stop:.2f}x（越低越好）</text>')

    leg_items = []
    for idx, row in enumerate(items_3d):
        it = row["item"]
        k = _item_key(it)
        pts = [p for p in trajs.get(k, []) if p.get("ratio") is not None]
        col = SERIES_COLORS[idx % len(SERIES_COLORS)]
        if pts:
            pstr = " ".join(f"{tx(p['round']):.1f},{ty(p['ratio']):.1f}" for p in pts)
            svg_d.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2.1"/>')
            for p in pts:
                svg_d.append(f'<circle cx="{tx(p["round"]):.1f}" cy="{ty(p["ratio"]):.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')
            last = pts[-1]
            svg_d.append(f'<text x="{tx(last["round"])+4:.1f}" y="{ty(last["ratio"])+3:.1f}" font-size="9.2" font-weight="600" fill="{col}">{last["ratio"]:.2f}x</text>')
        leg_items.append(f'<span class="leg-item"><i style="background:{col}"></i>{it["name"][:14]}</span>')

    svg_d.append(f'<text x="{(TL+TR)/2:.1f}" y="{TB+33}" font-size="10.5" fill="#444441" text-anchor="middle">3D 通信重叠倍数趋势（实测/理想底 · 降入蓝区即达标）</text>')
    svg_d.append("</svg>")

    html_block = f"""
    <div class="grid-2d">
      <div class="panel">
        <div class="stage3d">
          <div class="leg3d"><span>WebGL 真 3D 实时轨迹（灰球=R0 → 箭柱=逐轮向屋顶爬升）</span><span>拖拽旋转</span></div>
          <canvas id="gl-3d"></canvas>
          <svg id="ldr-3d"></svg>
          <div id="hud-3d"></div>
        </div>
      </div>
      <div class="panel">{''.join(svg_d)}<div class="leg-row">{''.join(leg_items)}</div></div>
    </div>"""

    ops_json = json.dumps(gl_ops, ensure_ascii=False)
    js_block = f"""<script>
    (function(){{
      var OPS = {ops_json};
      var cvs = document.getElementById('gl-3d'); if(!cvs) return;
      var gl = cvs.getContext('webgl',{{antialias:true,alpha:false,preserveDrawingBuffer:true}}); if(!gl) return;
      var vs='attribute vec3 aP,aN;uniform mat4 uM;varying vec3 vN,vW;void main(){{vW=aP;vN=aN;gl_Position=uM*vec4(aP,1.0);}}';
      var fs='precision mediump float;uniform vec4 uC;uniform vec3 uE;uniform float uF;varying vec3 vN,vW;void main(){{vec3 N=normalize(vN);if(!gl_FrontFacing)N=-N;vec3 L1=normalize(vec3(0.6,1.2,0.8)),L2=normalize(vec3(-0.7,0.5,-0.5)),V=normalize(uE-vW),H=normalize(L1+V);float d=0.45+0.42*max(dot(N,L1),0.0)+0.15*max(dot(N,L2),0.0),s=pow(max(dot(N,H),0.0),28.0)*0.22;vec3 c=uC.rgb*d+vec3(s);float a=uC.a;if(uF>0.5){{float f=pow(1.0-abs(dot(N,V)),2.1);c=mix(c,vec3(1.0),f*0.26);a=clamp(a+f*0.20,0.0,0.95);}}gl_FragColor=vec4(c,a);}}';
      function sh(t,s){{var o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}}
      var pg=gl.createProgram();gl.attachShader(pg,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pg,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pg);gl.useProgram(pg);
      var loc={{p:gl.getAttribLocation(pg,'aP'),n:gl.getAttribLocation(pg,'aN'),m:gl.getUniformLocation(pg,'uM'),c:gl.getUniformLocation(pg,'uC'),e:gl.getUniformLocation(pg,'uE'),f:gl.getUniformLocation(pg,'uF'),bp:gl.createBuffer(),bn:gl.createBuffer()}};
      function vSub(a,b){{return[a[0]-b[0],a[1]-b[1],a[2]-b[2]];}}
      function vCross(a,b){{return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}}
      function vDot(a,b){{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}}
      function vNorm(a){{var l=Math.hypot(a[0],a[1],a[2])||1;return[a[0]/l,a[1]/l,a[2]/l];}}
      function mPersp(fov,asp,n,f){{var t=1/Math.tan(fov/2),nf=1/(n-f);return new Float32Array([t/asp,0,0,0,0,t,0,0,0,0,(f+n)*nf,-1,0,0,2*f*n*nf,0]);}}
      function mLookAt(e,c,u){{var z=vNorm(vSub(e,c)),x=vNorm(vCross(u,z)),y=vCross(z,x);return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-vDot(x,e),-vDot(y,e),-vDot(z,e),1]);}}
      function mMul(a,b){{var o=new Float32Array(16);for(var c=0;c<4;c++)for(var r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o;}}
      function proj(vp,p,w,h){{var x=vp[0]*p[0]+vp[4]*p[1]+vp[8]*p[2]+vp[12],y=vp[1]*p[0]+vp[5]*p[1]+vp[9]*p[2]+vp[13],z=vp[2]*p[0]+vp[6]*p[1]+vp[10]*p[2]+vp[14],ww=vp[3]*p[0]+vp[7]*p[1]+vp[11]*p[2]+vp[15];if(ww<=0.01)return null;return[(x/ww*0.5+0.5)*w,(0.5-y/ww*0.5)*h,z/ww];}}
      function toW(c){{return[(c[0]-0.5)*2.0, c[2]*1.40, (0.5-c[1])*2.0];}}
      function qM(p0,p1,p2,p3){{var n=vNorm(vCross(vSub(p1,p0),vSub(p2,p0)));return{{p:new Float32Array([].concat(p0,p1,p2,p0,p2,p3)),n:new Float32Array([].concat(n,n,n,n,n,n))}};}}
      function boxM(x0,y0,z0,x1,y1,z1){{var ps=[],ns=[];function f(a,b,c,d,n){{ps.push.apply(ps,a.concat(b,c,a,c,d));for(var i=0;i<6;i++)ns.push.apply(ns,n);}}f([x0,y1,z1],[x1,y1,z1],[x1,y1,z0],[x0,y1,z0],[0,1,0]);f([x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[x0,y0,z1],[0,-1,0]);f([x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],[0,0,1]);f([x1,y0,z0],[x0,y0,z0],[x0,y1,z0],[x1,y1,z0],[0,0,-1]);f([x1,y0,z1],[x1,y0,z0],[x1,y1,z0],[x1,y1,z1],[1,0,0]);f([x0,y0,z0],[x0,y0,z1],[x0,y1,z1],[x0,y1,z0],[-1,0,0]);return{{p:new Float32Array(ps),n:new Float32Array(ns)}};}}
      function sph(c,r,s,k){{var ps=[],ns=[];for(var i=0;i<s;i++){{var t0=i/s*Math.PI,t1=(i+1)/s*Math.PI;for(var j=0;j<k;j++){{var f0=j/k*Math.PI*2,f1=(j+1)/k*Math.PI*2;function pt(t,f){{var nx=Math.sin(t)*Math.cos(f),ny=Math.cos(t),nz=Math.sin(t)*Math.sin(f);return[[c[0]+r*nx,c[1]+r*ny,c[2]+r*nz],[nx,ny,nz]];}}var a=pt(t0,f0),b=pt(t1,f0),d=pt(t1,f1),e=pt(t0,f1);ps.push.apply(ps,a[0].concat(b[0],d[0],a[0],d[0],e[0]));ns.push.apply(ns,a[1].concat(b[1],d[1],a[1],d[1],e[1]));}}}}return{{p:new Float32Array(ps),n:new Float32Array(ns)}};}}
      function cyl(p0,p1,r0,r1,k){{var d=vSub(p1,p0),l=Math.hypot(d[0],d[1],d[2]);if(l<1e-4)return{{p:new Float32Array(0),n:new Float32Array(0)}};var ax=[d[0]/l,d[1]/l,d[2]/l],up=Math.abs(ax[1])<0.9?[0,1,0]:[1,0,0],u=vNorm(vCross(up,ax)),v=vCross(ax,u),ps=[],ns=[];for(var i=0;i<k;i++){{var a0=i/k*Math.PI*2,a1=(i+1)/k*Math.PI*2;var n0=[Math.cos(a0)*u[0]+Math.sin(a0)*v[0],Math.cos(a0)*u[1]+Math.sin(a0)*v[1],Math.cos(a0)*u[2]+Math.sin(a0)*v[2]];var n1=[Math.cos(a1)*u[0]+Math.sin(a1)*v[0],Math.cos(a1)*u[1]+Math.sin(a1)*v[1],Math.cos(a1)*u[2]+Math.sin(a1)*v[2]];var q0=[p0[0]+n0[0]*r0,p0[1]+n0[1]*r0,p0[2]+n0[2]*r0],q1=[p0[0]+n1[0]*r0,p0[1]+n1[1]*r0,p0[2]+n1[2]*r0],q2=[p1[0]+n1[0]*r1,p1[1]+n1[1]*r1,p1[2]+n1[2]*r1],q3=[p1[0]+n0[0]*r1,p1[1]+n0[1]*r1,p1[2]+n0[2]*r1];ps.push.apply(ps,q0.concat(q1,q2,q0,q2,q3));ns.push.apply(ns,n0.concat(n1,n1,n0,n1,n0));}}return{{p:new Float32Array(ps),n:new Float32Array(ns)}};}}
      function drawM(m,col,fr){{if(!m.p.length)return;gl.bindBuffer(gl.ARRAY_BUFFER,loc.bp);gl.bufferData(gl.ARRAY_BUFFER,m.p,gl.DYNAMIC_DRAW);gl.enableVertexAttribArray(loc.p);gl.vertexAttribPointer(loc.p,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ARRAY_BUFFER,loc.bn);gl.bufferData(gl.ARRAY_BUFFER,m.n,gl.DYNAMIC_DRAW);gl.enableVertexAttribArray(loc.n);gl.vertexAttribPointer(loc.n,3,gl.FLOAT,false,0,0);gl.uniform4f(loc.c,col[0],col[1],col[2],col[3]);gl.uniform1f(loc.f,fr?1:0);gl.drawArrays(gl.TRIANGLES,0,m.p.length/3);}}
      function drawL(segs,col){{var a=[];segs.forEach(function(s){{a.push(s[0][0],s[0][1],s[0][2],s[1][0],s[1][1],s[1][2]);}});var p=new Float32Array(a),n=new Float32Array(a.length);for(var i=1;i<n.length;i+=3)n[i]=1;gl.bindBuffer(gl.ARRAY_BUFFER,loc.bp);gl.bufferData(gl.ARRAY_BUFFER,p,gl.DYNAMIC_DRAW);gl.enableVertexAttribArray(loc.p);gl.vertexAttribPointer(loc.p,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ARRAY_BUFFER,loc.bn);gl.bufferData(gl.ARRAY_BUFFER,n,gl.DYNAMIC_DRAW);gl.enableVertexAttribArray(loc.n);gl.vertexAttribPointer(loc.n,3,gl.FLOAT,false,0,0);gl.uniform4f(loc.c,col[0],col[1],col[2],col[3]);gl.uniform1f(loc.f,0);gl.drawArrays(gl.LINES,0,p.length/3);}}

      var xR=0.42,yR=0.45,zT=0.88,gr=[];
      for(var i=0;i<=4;i++){{var t=i/4;gr.push([toW([t,0,0]),toW([t,1,0])],[toW([0,t,0]),toW([1,t,0])]);}}
      var ed=[[toW([0,yR,0.08]),toW([xR,yR,zT])],[toW([xR,yR,zT]),toW([xR,1,zT])],[toW([xR,1,zT]),toW([0,1,0.08])],[toW([0,1,0.08]),toW([0,yR,0.08])],[toW([xR,yR,zT]),toW([1,yR,zT])],[toW([1,yR,zT]),toW([1,1,zT])],[toW([1,1,zT]),toW([xR,1,zT])],[toW([xR,0,0.06]),toW([1,0,0.06])],[toW([1,0,0.06]),toW([1,yR,zT])],[toW([xR,0,0.06]),toW([xR,yR,zT])],[toW([0,1,0]),toW([0,1,1.02])]];
      var plinth=boxM(-1.05,-0.07,-1.05,1.05,0,1.05);
      var rH=qM(toW([0,yR,0.08]),toW([xR,yR,zT]),toW([xR,1,zT]),toW([0,1,0.08]));
      var rT=qM(toW([xR,yR,zT]),toW([1,yR,zT]),toW([1,1,zT]),toW([xR,1,zT]));
      var rC=qM(toW([xR,0,0.06]),toW([1,0,0.06]),toW([1,yR,zT]),toW([xR,yR,zT]));
      var yaw=0.62,pitch=0.44,dist=5.05,drag=null;
      cvs.addEventListener('pointerdown',function(e){{drag={{x:e.clientX,y:e.clientY,yaw:yaw,pitch:pitch}};cvs.setPointerCapture(e.pointerId);}});
      cvs.addEventListener('pointermove',function(e){{if(!drag)return;yaw=drag.yaw-(e.clientX-drag.x)*0.008;pitch=Math.max(0.08,Math.min(1.25,drag.pitch+(e.clientY-drag.y)*0.007));draw();}});
      cvs.addEventListener('pointerup',function(){{drag=null;}});

      function draw(){{
        var w=cvs.clientWidth||520,h=cvs.clientHeight||310,dpr=window.devicePixelRatio||1;
        if(cvs.width!==Math.round(w*dpr)||cvs.height!==Math.round(h*dpr)){{cvs.width=Math.round(w*dpr);cvs.height=Math.round(h*dpr);}}
        gl.viewport(0,0,cvs.width,cvs.height);
        var eye=[Math.sin(yaw)*Math.cos(pitch)*dist,0.54+Math.sin(pitch)*dist,Math.cos(yaw)*Math.cos(pitch)*dist];
        var vp=mMul(mPersp(0.58,w/h,0.1,30),mLookAt(eye,[0,0.42,0],[0,1,0]));
        gl.clearColor(0.985,0.980,0.965,1.0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
        gl.uniformMatrix4fv(loc.m,false,vp);gl.uniform3f(loc.e,eye[0],eye[1],eye[2]);
        gl.depthMask(true);
        drawM(plinth,[0.93,0.92,0.89,1.0],false);
        drawL(gr,[0.80,0.79,0.75,1.0]);

        var hud=document.getElementById('hud-3d'),ldr=document.getElementById('ldr-3d');
        hud.innerHTML=''; ldr.innerHTML='';
        var tags=[];
        OPS.forEach(function(op){{
          var ws=op.path.map(toW), c=op.col;
          var wLast=ws[ws.length-1];
          drawM(cyl([wLast[0],0.006,wLast[2]],[wLast[0],0.014,wLast[2]],0.075,0.075,16),[0.55,0.54,0.50,0.32],false);
          drawL([[wLast[0],0.014,wLast[2]],wLast],[0.60,0.59,0.55,0.45]);
          if(ws.length>=2){{
            drawM(sph(ws[0],0.038,10,14),[0.68,0.67,0.63,1.0],false);
            for(var k=0;k<ws.length-1;k++){{
              var a=ws[k],b=ws[k+1],d=vSub(b,a),len=Math.hypot(d[0],d[1],d[2]);
              if(len>0.03){{
                var ax=vNorm(d), isEnd=(k===ws.length-2);
                if(isEnd){{
                  var cb=[b[0]-ax[0]*0.10,b[1]-ax[1]*0.10,b[2]-ax[2]*0.10];
                  drawM(cyl([a[0]+ax[0]*0.03,a[1]+ax[1]*0.03,a[2]+ax[2]*0.03],cb,0.016,0.016,12),[c[0],c[1],c[2],1.0],false);
                  drawM(cyl(cb,[b[0]-ax[0]*0.025,b[1]-ax[1]*0.025,b[2]-ax[2]*0.025],0.040,0.002,14),[c[0],c[1],c[2],1.0],false);
                }} else {{
                  drawM(cyl(a,b,0.013,0.013,10),[c[0],c[1],c[2],0.7],false);
                  drawM(sph(b,0.030,10,12),[c[0],c[1],c[2],0.85],false);
                }}
              }}
            }}
          }}
          drawM(sph(wLast,0.052,14,18),[c[0],c[1],c[2],1.0],false);
          var sp=proj(vp,[wLast[0],wLast[1]+0.07,wLast[2]],w,h);
          if(sp){{
            var dv=document.createElement('div'); dv.className='tag3d';
            var hex='rgb('+Math.round(c[0]*255)+','+Math.round(c[1]*255)+','+Math.round(c[2]*255)+')';
            dv.innerHTML='<span class="tn">'+op.name+'</span><span class="ts" style="color:'+hex+'">'+op.tag+'</span>';
            hud.appendChild(dv);
            tags.push({{el:dv,ax:sp[0],ay:sp[1],x:sp[0],y:sp[1]-24,bw:dv.offsetWidth||115,bh:dv.offsetHeight||32,col:hex}});
          }}
        }});
        for(var it=0;it<22;it++){{
          for(var i=0;i<tags.length;i++)for(var j=i+1;j<tags.length;j++){{
            var a=tags[i],b=tags[j],ox=(a.bw+b.bw)*0.5+10-Math.abs(a.x-b.x),oy=(a.bh+b.bh)*0.5+8-Math.abs(a.y-b.y);
            if(ox>0&&oy>0){{if(oy<ox*1.15){{var dy=a.y<=b.y?-1:1;a.y+=dy*oy*0.52;b.y-=dy*oy*0.52;}}else{{var dx=a.x<=b.x?-1:1;a.x+=dx*ox*0.52;b.x-=dx*ox*0.52;}}}}
          }}
          tags.forEach(function(t){{t.x=Math.max(t.bw*0.5+8,Math.min(w-t.bw*0.5-8,t.x));t.y=Math.max(t.bh*0.5+42,Math.min(h-t.bh*0.5-18,t.y));}});
        }}
        tags.forEach(function(t){{
          t.el.style.left=t.x.toFixed(1)+'px'; t.el.style.top=(t.y+t.bh*0.5).toFixed(1)+'px';
          if(Math.hypot(t.x-t.ax,(t.y+t.bh*0.5)-t.ay)>8){{
            var ln=document.createElementNS('http://www.w3.org/2000/svg','line');
            ln.setAttribute('x1',t.ax.toFixed(1));ln.setAttribute('y1',t.ay.toFixed(1));ln.setAttribute('x2',t.x.toFixed(1));ln.setAttribute('y2',(t.y+t.bh*0.45).toFixed(1));
            ln.setAttribute('stroke',t.col);ln.setAttribute('stroke-width','1.2');ln.setAttribute('stroke-opacity','0.65');ln.setAttribute('stroke-dasharray','3 2.5');
            ldr.appendChild(ln);
          }}
        }});
        gl.depthMask(false);
        drawM(rH,[0.22,0.54,0.87,0.25],true);drawM(rT,[0.33,0.29,0.72,0.23],true);drawM(rC,[0.83,0.33,0.49,0.27],true);drawL(ed,[0.28,0.26,0.42,0.84]);
        gl.depthMask(true);
        [{{p:toW([0.55,-0.12,0]),t:'显存强度 →',c:'#0C447C'}},{{p:toW([-0.14,0.52,0]),t:'← 通信强度',c:'#831843'}},{{p:toW([-0.10,1.04,1.06]),t:'有效吞吐 ↑',c:'#3C3489'}}].forEach(function(ax){{
          var q=proj(vp,ax.p,w,h); if(!q) return;
          var sp=document.createElement('div'); sp.className='ax3d';
          sp.style.left=Math.max(46,Math.min(w-48,q[0])).toFixed(1)+'px'; sp.style.top=Math.max(38,Math.min(h-10,q[1])).toFixed(1)+'px';
          sp.style.color=ax.c; sp.textContent=ax.t; hud.appendChild(sp);
        }});
      }}
      draw();
    }})();
    </script>"""
    return (html_block, js_block)


def build_html_report(
    data: dict[str, Any],
    gpu_spec: dict[str, Any],
    judged: list[dict[str, Any]],
    trajs: dict[str, list[dict[str, Any]]],
    rounds_all: list[int],
    max_ratio_stop: float,
) -> str:
    gpu_name = data.get("gpu", "unknown").upper()
    round_num = data.get("round", 1)
    n_open = sum(1 for x in judged if x["judge"]["status"] in ("OPEN", "PROFILE_DEEP_DIVE", "VERIFY_SOTA", "PROBE_SOTA"))
    n_probe = sum(1 for x in judged if x["judge"]["status"] in ("PROFILE_DEEP_DIVE", "VERIFY_SOTA", "PROBE_SOTA"))
    n_reg = sum(1 for x in judged if x["judge"]["status"] == "REGRESSION")
    n_stop = sum(1 for x in judged if x["judge"]["status"].startswith("STOP"))
    verdict = "ALLOW_STOP" if (n_open == 0 and n_reg == 0) else "CONTINUE_NEXT_ROUND"
    v_color = "#185FA5" if verdict == "ALLOW_STOP" else "#993C1D"
    v_bg = "#E6F1FB" if verdict == "ALLOW_STOP" else "#FAECE7"

    items_2d = [r for r in judged if r["item"].get("category") != "comm_3d"]
    items_3d = [r for r in judged if r["item"].get("category") == "comm_3d"]

    sec_2d = _build_2d_section(gpu_spec, items_2d, trajs, rounds_all)
    sec_3d, js_3d = _build_3d_section(items_3d, trajs, rounds_all, max_ratio_stop)

    rows_html = []
    for row in judged:
        it = row["item"]
        j = row["judge"]
        st = j["status"]
        b_cls = "b-stop" if st.startswith("STOP") else ("b-reg" if st == "REGRESSION" else ("b-probe" if st in ("PROFILE_DEEP_DIVE", "VERIFY_SOTA", "PROBE_SOTA") else "b-open"))
        cat_lbl = {"single_2d": "2D单核", "multi_serial": "多核串行", "comm_3d": "3D含通信"}.get(it.get("category", "single_2d"), "2D")
        pts = trajs.get(_item_key(it), [])
        if it.get("category") == "comm_3d":
            trend_s = " → ".join(f"{p['label']}:{p['ratio']:.2f}x" for p in pts if p.get("ratio") is not None) or "待首次多卡实测"
        else:
            trend_s = " → ".join(f"{p['label']}:{p['sol']:.0f}%" for p in pts)
        rows_html.append(
            f'<tr><td><b>{it["name"]}</b> <span class="tag">{cat_lbl}</span></td>'
            f'<td>{j["speedup"]:.2f}×</td>'
            f'<td class="mono">{trend_s}</td>'
            f'<td><span class="badge {b_cls}">{st}</span></td>'
            f'<td>{j["reason"]}</td></tr>'
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>{gpu_name} Round {round_num} 实时趋势与看图自判报告</title>
<style>
  body {{ margin:0; padding:14px; background:#FAF9F5; color:#1A1A1A; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif; }}
  .wrap {{ max-width:960px; margin:0 auto; display:flex; flex-direction:column; gap:10px; }}
  .top {{ display:flex; justify-content:space-between; align-items:center; padding:10px 14px; background:{v_bg}; border:1px solid {v_color}; border-radius:9px; }}
  .top h1 {{ margin:0; font-size:15px; font-weight:600; color:{v_color}; }}
  .top span {{ font-size:12px; color:#2C2C2A; }}
  .grid-2d {{ display:grid; grid-template-columns:1.52fr 1fr; gap:10px; align-items:stretch; }}
  .panel {{ background:#FFFFFF; border:1px solid #D3D1C7; border-radius:9px; padding:6px; display:flex; flex-direction:column; justify-content:space-between; }}
  .chart-svg {{ width:100%; height:auto; display:block; }}
  .leg-row {{ display:flex; flex-wrap:wrap; gap:8px; padding:4px 6px 2px; font-size:10px; color:#444441; }}
  .leg-item i {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:4px; vertical-align:-1px; }}
  .stage3d {{ position:relative; width:100%; height:316px; border-radius:7px; overflow:hidden; background:#FAF9F5; }}
  #gl-3d {{ width:100%; height:100%; display:block; cursor:grab; }}
  #ldr-3d {{ position:absolute; inset:0; width:100%; height:100%; pointer-events:none; overflow:visible; }}
  #hud-3d {{ position:absolute; inset:0; pointer-events:none; overflow:hidden; }}
  .leg3d {{ position:absolute; top:6px; left:8px; right:8px; display:flex; justify-content:space-between; background:rgba(255,255,255,0.92); border:1px solid #E2DFD7; border-radius:5px; padding:3px 8px; font-size:9.8px; color:#2C2C2A; z-index:20; pointer-events:none; }}
  .tag3d {{ position:absolute; transform:translate(-50%,-100%); background:rgba(255,255,255,0.94); border:1px solid #D3D1C7; border-radius:5px; padding:2px 6px; font-size:10px; line-height:1.25; white-space:nowrap; }}
  .tag3d .tn {{ font-weight:600; color:#1F1E1D; display:block; }}
  .tag3d .ts {{ font-size:9.2px; display:block; }}
  .ax3d {{ position:absolute; transform:translate(-50%,-50%); font-size:9.8px; font-weight:600; background:rgba(250,249,245,0.88); padding:1px 5px; border-radius:4px; white-space:nowrap; }}
  table {{ width:100%; border-collapse:collapse; background:#FFFFFF; border:1px solid #D3D1C7; border-radius:9px; overflow:hidden; font-size:11.2px; }}
  th, td {{ padding:6px 9px; border-bottom:1px solid #ECEAE4; text-align:left; }}
  th {{ background:#F1EFE8; font-weight:600; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.3px; color:#2C2C2A; }}
  .tag {{ font-size:9.8px; padding:1px 5px; border-radius:4px; background:#F1EFE8; color:#5F5E5A; margin-left:4px; }}
  .badge {{ font-size:10.2px; font-weight:600; padding:2px 7px; border-radius:99px; border:1px solid; white-space:nowrap; }}
  .b-stop {{ background:#E6F1FB; color:#0C447C; border-color:#85B7EB; }}
  .b-probe {{ background:#FEF3C7; color:#92400E; border-color:#F59E0B; }}
  .b-open {{ background:#EEEDFE; color:#3C3489; border-color:#AFA9EC; }}
  .b-reg  {{ background:#FAECE7; color:#712B13; border-color:#F0997B; }}
</style></head>
<body><div class="wrap">
  <div class="top">
    <h1>{gpu_name} · Round {round_num} 实时趋势与看图自判：{verdict}</h1>
    <span>已追踪 {len(rounds_all)} 轮 · STOP: {n_stop} · PROBE 达标再探: {n_probe} · OPEN: {n_open - n_probe} · REGRESSION: {n_reg}</span>
  </div>
  {sec_2d}
  {sec_3d}
  <table>
    <thead><tr><th>算子与类别</th><th>相对基线</th><th>实时轮次趋势（R0→当前）</th><th>状态</th><th>裁决依据与下一步</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</div>
{js_3d}
</body></html>
"""


def render_png(html_path: Path, png_path: Path) -> None:
    script = f"""
const {{ chromium }} = require("playwright-core");
(async () => {{
  const browser = await chromium.launch({{
    executablePath: "{CHROME_PATH}",
    headless: true,
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"]
  }});
  const page = await browser.newPage({{ viewport: {{ width: 1020, height: 1400 }}, deviceScaleFactor: 2 }});
  await page.goto("file://{html_path}", {{ waitUntil: "networkidle" }});
  await page.waitForTimeout(350);
  const wrap = await page.$(".wrap");
  const box = await wrap.boundingBox();
  await page.screenshot({{ path: "{png_path}", clip: {{ x: Math.max(0, box.x-10), y: Math.max(0, box.y-10), width: box.width+20, height: box.height+20 }} }});
  await browser.close();
}})();
"""
    env = dict(**os.environ)
    if PW_NODE_PATH:
        env["NODE_PATH"] = PW_NODE_PATH
    subprocess.run(["node", "-e", script], check=True, env=env)


def main() -> None:
    ap = argparse.ArgumentParser(description="2D+3D Roofline 实时趋势与看图自判闭环裁判")
    ap.add_argument("--input", required=True, help="当轮实测 JSON 路径")
    ap.add_argument("--targets", help="只读目标清单 targets_*.json 路径（少报任一目标退出码 3 拒审）")
    ap.add_argument("--out-dir", required=True, help="输出 HTML/PNG/裁决 JSON 目录")
    ap.add_argument("--history-dir", help="可选：显式指定历史 round_*.json 目录（默认自动扫输入目录与 live_rounds）")
    ap.add_argument("--window-tag", help="可选：显式指定窗口标签（bw_2d/hp_2d/bw_3d/hp_3d）")
    ap.add_argument("--live-dir", type=Path, default=None, help="可选：自定义实时轮次归档根目录")
    ap.add_argument("--no-live-sync", action="store_true", help="跳过写入 live_rounds 归档目录")
    ap.add_argument("--specs", default=str(DEFAULT_GPU_SPECS), help="gpu_specs.yaml 路径")
    ap.add_argument("--render-png", action="store_true", help="用本机 Chrome 渲染 2x PNG（含 WebGL 3D）供 agent 亲眼看图")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.specs).read_text(encoding="utf-8"))
    input_path = Path(args.input)
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if args.window_tag:
        data["window_tag"] = args.window_tag

    if args.targets:
        t_cfg = json.loads(Path(args.targets).read_text(encoding="utf-8"))
        req_ids = [t["id"] for t in t_cfg.get("required_targets", [])]
        got_ids = {it.get("id") or it.get("name") for it in data.get("items", [])}
        missing = [rid for rid in req_ids if rid not in got_ids]
        if missing:
            print(f"MISSING_TARGETS={missing}")
            print("VERDICT=REJECT_INCOMPLETE_REPORT")
            sys.exit(3)

    gpu_key = data["gpu"]
    if gpu_key not in cfg["gpus"]:
        raise SystemExit(f"Unknown gpu '{gpu_key}', expected one of {list(cfg['gpus'].keys())}")

    gpu_spec = cfg["gpus"][gpu_key]
    thresholds = cfg["stopping_thresholds"]
    per_gpu_th = cfg.get("per_gpu_stopping_thresholds", {}).get(gpu_key, {})
    max_ratio_stop = float(thresholds["comm_hybrid"]["max_ratio_vs_ideal_overlap"])
    # Fill per-GPU default stop_pct if an item omitted stop_pct (avoid applying B200% to H100/H20)
    default_gpu_stop = float(per_gpu_th.get("tc_gemm_bf16_sol_pct", 65.0))
    for it in data["items"]:
        if it.get("category") != "comm_3d" and "stop_pct" not in it:
            sub = str(it.get("op_subtype", ""))
            it["stop_pct"] = float(per_gpu_th.get(sub, default_gpu_stop))

    wtag = infer_window_tag(data, args.targets)
    live_root = args.live_dir if args.live_dir is not None else LIVE_ROUNDS_ROOT
    live_dir = live_root / wtag
    history = load_round_history(data, input_path, live_dir, Path(args.history_dir) if args.history_dir else None)
    rounds_all = [int(h.get("round", 1)) for h in history]

    prev_items: dict[str, dict[str, Any]] = {}
    if len(history) >= 2:
        for pit in history[-2].get("items", []):
            prev_items[_item_key(pit)] = pit

    judged = []
    for it in data["items"]:
        k = _item_key(it)
        pit = prev_items.get(k)
        prev_met = _met_sota_line(pit, thresholds) if pit else False
        gain_pct: float | None = None
        if pit:
            if it.get("category") == "comm_3d":
                r_prev = pit.get("ratio_vs_ideal_overlap")
                r_cur = it.get("ratio_vs_ideal_overlap")
                if r_prev and r_cur and float(r_cur) > 0:
                    gain_pct = (float(r_prev) - float(r_cur)) / float(r_prev) * 100.0
            else:
                lp = float(pit.get("lat_cur_us", 0.0))
                lc = float(it.get("lat_cur_us", 0.0))
                if lp > 0 and lc > 0:
                    gain_pct = (lp - lc) / lp * 100.0
                else:
                    sp = float(pit.get("sol_cur_pct", 0.0))
                    sc = float(it.get("sol_cur_pct", 0.0))
                    if sp > 0:
                        gain_pct = (sc - sp) / sp * 100.0
        judged.append({"item": it, "judge": judge_item(it, thresholds, prev_met_sota=prev_met, last_gain_pct=gain_pct)})

    trajs = build_trajectories(history, judged)

    n_open = sum(1 for x in judged if x["judge"]["status"] in ("OPEN", "PROFILE_DEEP_DIVE", "VERIFY_SOTA", "PROBE_SOTA"))
    n_probe = sum(1 for x in judged if x["judge"]["status"] in ("PROFILE_DEEP_DIVE", "VERIFY_SOTA", "PROBE_SOTA"))
    n_reg = sum(1 for x in judged if x["judge"]["status"] == "REGRESSION")
    n_stop = sum(1 for x in judged if x["judge"]["status"].startswith("STOP"))
    verdict = "ALLOW_STOP" if (n_open == 0 and n_reg == 0) else "CONTINUE_NEXT_ROUND"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{gpu_key}_r{data.get('round', 1)}_loop_judge"
    html_path = out_dir / f"{stem}.html"
    png_path = out_dir / f"{stem}.png"
    json_path = out_dir / f"{stem}.json"

    html_content = build_html_report(data, gpu_spec, judged, trajs, rounds_all, max_ratio_stop)
    html_path.write_text(html_content, encoding="utf-8")

    summary = {
        "gpu": gpu_key,
        "window_tag": wtag,
        "round": data.get("round", 1),
        "rounds_tracked": rounds_all,
        "verdict": verdict,
        "counts": {"stop": n_stop, "open": n_open, "regression": n_reg},
        "items": [
            {
                "id": _item_key(x["item"]),
                "name": x["item"]["name"],
                "category": x["item"].get("category"),
                "trajectory": trajs.get(_item_key(x["item"]), []),
                **x["judge"],
            }
            for x in judged
        ],
        "html": str(html_path),
        "png": str(png_path) if args.render_png else None,
    }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Auto-archive into live_rounds/<window_tag>/ for supervisor aggregation
    live_snap = None
    if not args.no_live_sync:
        live_dir.mkdir(parents=True, exist_ok=True)
        live_snap = live_dir / f"{gpu_key}_round_{data.get('round', 1)}.json"
        live_snap.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        (live_dir / f"{gpu_key}_latest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.render_png:
        render_png(html_path, png_path)

    print(f"GPU={gpu_key} WINDOW={wtag} ROUND={data.get('round', 1)} TRACKED_ROUNDS={rounds_all} STOP={n_stop} OPEN={n_open} REGRESSION={n_reg}")
    for x in judged:
        k = _item_key(x["item"])
        pts = trajs.get(k, [])
        if x["item"].get("category") == "comm_3d":
            ts = "->".join(f"{p['label']}:{p['ratio']:.2f}x" for p in pts if p.get("ratio") is not None) or "pending"
        else:
            ts = "->".join(f"{p['label']}:{p['sol']:.0f}%" for p in pts)
        print(f"  [{x['judge']['status']:10s}] {x['item']['name']:24s} ({x['judge']['speedup']:.2f}x | {ts}) - {x['judge']['reason']}")
    print(f"REPORT_HTML={html_path}")
    if args.render_png:
        print(f"REPORT_PNG={png_path}")
    if live_snap:
        print(f"LIVE_SNAPSHOT={live_snap}")
    print(f"VERDICT={verdict}")
    if verdict == "CONTINUE_NEXT_ROUND":
        print("TREND_ACTION=图上仍有 OPEN/回退项未达停手线，请先 read_file 亲眼看 REPORT_PNG 趋势斜率，然后继续下一轮深挖！")
    sys.exit(0 if verdict == "ALLOW_STOP" else 2)


if __name__ == "__main__":
    main()

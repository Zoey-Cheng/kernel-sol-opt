"""Visual Roofline report & live board renderer (flat palette, strictly NO green, zero Node/Playwright [F6, F7])."""
from __future__ import annotations

import html as _html
import json
import math
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

# Restrained flat palette (strictly NO green)
SERIES_COLORS = ["#534AB7", "#D85A30", "#185FA5", "#D4537E", "#D97706", "#5F5E5A"]
CLEARED_STATUSES = {"DONE_SOL", "DONE_WALL", "DONE_BUDGET", "BLOCKED_EXTERNAL"}


def _esc(text: Any) -> str:
    return _html.escape(str(text), quote=True)


def _trunc(text: Any, max_chars: int) -> str:
    s = str(text)
    if len(s) <= max_chars:
        return s
    return s[: max(1, max_chars - 3)].rstrip() + "..."


def _status_badge_class(status: str) -> str:
    if status in ("DONE_SOL", "DONE_WALL", "DONE_BUDGET"):
        return "b-done"
    if status == "BLOCKED_EXTERNAL":
        return "b-wait"
    if status in ("REGRESSION", "FLOOR_INVALIDATED", "BUDGET_ESCALATE"):
        return "b-err"
    if status in ("PROFILE_DEEP_DIVE", "R0_PENDING"):
        return "b-warn"
    return "b-open"


def find_headless_browser() -> str | None:
    """Discover Chrome/Chromium across Linux and macOS without Node or Playwright [F6]."""
    env_bin = os.environ.get("KSO_CHROME_PATH") or os.environ.get("KERNEL_SOL_CHROME_PATH")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if mac_chrome.is_file():
        return str(mac_chrome)
    return None


def render_png_from_html(html_path: Path, png_path: Path, width: int = 960, height: int = 860) -> dict[str, Any]:
    """Render HTML to 2x PNG via native headless Chrome/Chromium; degrade gracefully if unavailable."""
    browser = find_headless_browser()
    if not browser:
        return {"rendered": False, "png": None, "reason": "No Chrome/Chromium binary found (SVG/HTML still emitted)"}
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        "--force-device-scale-factor=2",
        f"--screenshot={png_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode == 0 and png_path.is_file() and png_path.stat().st_size > 0:
            return {"rendered": True, "png": str(png_path), "browser": browser}
        return {"rendered": False, "png": None, "reason": f"browser exit {proc.returncode}: {proc.stderr[:160]}"}
    except Exception as exc:
        return {"rendered": False, "png": None, "reason": str(exc)}


def build_2d_roofline_svg(gpu_key: str, gpu_spec: dict[str, Any], items: list[dict[str, Any]]) -> str:
    """Build standalone 2D practical-axis Roofline SVG with R0->RN trajectories (zero green)."""
    W, H = 860, 320
    pl, pr, pt, pb = 62, 24, 34, 42
    pw, ph = W - pl - pr, H - pt - pb

    hbm_prac = float(gpu_spec.get("hbm_bw_practical_tb_s", gpu_spec["hbm_bw_tb_s"]))
    bf16_prac = float(gpu_spec.get("bf16_tc_practical_tflops", gpu_spec["bf16_tc_tflops"]))
    fp8_prac = float(gpu_spec.get("fp8_tc_practical_tflops", gpu_spec["fp8_tc_tflops"]))
    fp32_prac = float(gpu_spec.get("fp32_simt_practical_tflops", gpu_spec.get("fp32_simt_tflops", 50.0)))

    two_d = [it for it in items if it.get("category") != "comm_3d"]
    max_item_ai = 0.0
    for it in two_d:
        if it.get("ai"):
            max_item_ai = max(max_item_ai, float(it["ai"]))
        for p in it.get("trajectory", []):
            if p.get("ai"):
                max_item_ai = max(max_item_ai, float(p["ai"]))

    ai_min = 1.0
    if max_item_ai > 1600.0:
        ai_max = float(10 ** math.ceil(math.log10(max_item_ai * 1.5)))
    else:
        ai_max = 2000.0
    tf_min, tf_max = 1.0, max(fp8_prac * 1.25, 200.0)

    def sx(ai: float) -> float:
        a = max(ai_min, min(ai_max, max(ai, 1e-3)))
        return pl + pw * (math.log10(a) - math.log10(ai_min)) / (math.log10(ai_max) - math.log10(ai_min))

    def sy(tf: float) -> float:
        t = max(tf_min, min(tf_max, max(tf, 1e-3)))
        return pt + ph * (1.0 - (math.log10(t) - math.log10(tf_min)) / (math.log10(tf_max) - math.log10(tf_min)))

    # Practical BF16 & FP8 roof polylines
    def roof_pts(peak_tf: float) -> str:
        ridge = peak_tf / max(hbm_prac, 1e-6)
        pts = [(ai_min, min(peak_tf, ai_min * hbm_prac)), (ridge, peak_tf), (ai_max, peak_tf)]
        return " ".join(f"{sx(a):.1f},{sy(t):.1f}" for a, t in pts)

    grid_lines = []
    ai_tick = 1
    while ai_tick <= ai_max * 1.001:
        x = sx(float(ai_tick))
        grid_lines.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}" stroke="#E7E5DF" stroke-width="1"/>')
        grid_lines.append(f'<text x="{x:.1f}" y="{pt+ph+16}" font-size="10.5" fill="#5F5E5A" text-anchor="middle">{ai_tick}</text>')
        ai_tick *= 10
    for t in (1, 10, 100, 1000, 4000):
        if t <= tf_max:
            y = sy(t)
            grid_lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#E7E5DF" stroke-width="1"/>')
            grid_lines.append(f'<text x="{pl-8}" y="{y+3.5:.1f}" font-size="10.5" fill="#5F5E5A" text-anchor="end">{t}</text>')

    # Pre-register roof labels and data points for greedy label collision avoidance
    fp8_roof_y = sy(fp8_prac)
    bf16_roof_y = sy(bf16_prac)
    occupied: list[tuple[float, float, float, float]] = [
        (pl + pw - 210.0, fp8_roof_y - 16.0, pl + pw, fp8_roof_y),
        (pl + pw - 210.0, bf16_roof_y - 16.0, pl + pw, bf16_roof_y),
    ]

    series_data: list[tuple[dict[str, Any], str, list[tuple[float, float, str]]]] = []
    for idx, it in enumerate(two_d):
        col = SERIES_COLORS[idx % len(SERIES_COLORS)]
        traj = it.get("trajectory", [])
        coords = []
        for p in traj:
            ai = float(p.get("ai") or it.get("ai") or 10.0)
            tf = float(p.get("tf") or 0.0)
            if tf <= 0 and p.get("sol_practical_pct"):
                prec = str(it.get("precision", "bf16")).lower()
                roof_at_ai = min(fp8_prac if prec == "fp8" else bf16_prac, ai * hbm_prac)
                tf = roof_at_ai * (float(p["sol_practical_pct"]) / 100.0)
            if tf > 0:
                coords.append((sx(ai), sy(tf), str(p.get("label", ""))))
        series_data.append((it, col, coords))
        for cx, cy, _ in coords:
            occupied.append((cx - 6.0, cy - 6.0, cx + 6.0, cy + 6.0))

    def _overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ox * oy

    def _place_label(x: float, y: float, text_str: str) -> tuple[float, float, str, tuple[float, float, float, float]]:
        est_w = max(52.0, len(text_str) * 6.0 + 10.0)
        est_h = 16.0
        pad = 2.0
        # 16 staggered candidate offsets across +-6..+-62 px to avoid dense 8-target overlap
        cands = [
            (8.0, -6.0, "start"),
            (8.0, 14.0, "start"),
            (-8.0, -6.0, "end"),
            (-8.0, 14.0, "end"),
            (8.0, -24.0, "start"),
            (8.0, 32.0, "start"),
            (-8.0, -24.0, "end"),
            (-8.0, 32.0, "end"),
            (8.0, -42.0, "start"),
            (8.0, 50.0, "start"),
            (-8.0, -42.0, "end"),
            (-8.0, 50.0, "end"),
            (8.0, -60.0, "start"),
            (8.0, 68.0, "start"),
            (-8.0, -60.0, "end"),
            (-8.0, 68.0, "end"),
        ]
        best = None
        best_cost = float("inf")
        for dx, dy, anchor in cands:
            tx = x + dx
            ty = y + dy
            bx0 = tx - 4.0 if anchor == "start" else tx - est_w + 4.0
            bx1 = bx0 + est_w
            by0 = ty - 12.0
            by1 = by0 + est_h
            # Heavy penalty for escaping plot frame
            oob = (
                max(0.0, pl - bx0)
                + max(0.0, bx1 - (pl + pw - 2.0))
                + max(0.0, pt - by0)
                + max(0.0, by1 - (pt + ph - 2.0))
            )
            padded_box = (bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
            ov = sum(_overlap_area(padded_box, occ) for occ in occupied)
            dist_pen = (abs(dy) * 0.05) if ov == 0.0 and oob == 0.0 else 0.0
            cost = oob * 1000.0 + ov + dist_pen
            if cost < best_cost:
                best_cost = cost
                best = (tx, ty, anchor, (bx0, by0, bx1, by1))
                if ov == 0.0 and oob == 0.0 and abs(dy) <= 14.0:
                    break
        assert best is not None
        bx0, by0, bx1, by1 = best[3]
        occupied.append((bx0 - pad, by0 - pad, bx1 + pad, by1 + pad))
        return best

    series_elems = []
    has_unfused_marker = False
    for it, col, coords in series_data:
        tid_low = str(it.get("id") or it.get("name") or "").lower()
        raw_track = str(it.get("track") or ("backward_tol" if any(k in tid_low for k in ("bwd", "vjp", "train")) else "forward_0ulp")).lower()
        tr_tag = "bwd" if "backward" in raw_track else "fwd"
        fm_tag = "single" if str(it.get("category", "single_2d")) == "single_2d" else "fused"
        g_parts: list[str] = []
        if len(coords) >= 2:
            pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
            g_parts.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2" stroke-linecap="round"/>')
        u_pct = it.get("unfused_sol_pct")
        if u_pct is not None and coords:
            lx = coords[-1][0]
            sp_cur = it.get("sol_practical_pct")
            tf_cur = it.get("tf")
            if tf_cur and sp_cur and float(sp_cur) > 0.0:
                u_tf = float(tf_cur) * (float(u_pct) / float(sp_cur))
            else:
                ai_cur = float(it.get("ai") or 10.0)
                prec = str(it.get("precision", "bf16")).lower()
                peak_p = fp8_prac if prec == "fp8" else (fp32_prac if prec == "fp32_simt" else bf16_prac)
                u_tf = min(peak_p, ai_cur * hbm_prac) * (float(u_pct) / 100.0)
            if u_tf > 0.0:
                uy = sy(u_tf)
                g_parts.append(
                    f'<circle cx="{lx:.1f}" cy="{uy:.1f}" r="4.6" fill="none" stroke="{col}" stroke-width="1.4" stroke-dasharray="2 1.5"/>'
                )
                has_unfused_marker = True
        for j, (x, y, lbl) in enumerate(coords):
            is_last = j == len(coords) - 1
            fill = col if is_last else "#FAF9F5"
            if tr_tag == "bwd":
                d = 5.4 if is_last else 3.4
                pts = f"{x:.1f},{y-d:.1f} {x+d:.1f},{y:.1f} {x:.1f},{y+d:.1f} {x-d:.1f},{y:.1f}"
                g_parts.append(f'<polygon points="{pts}" fill="{fill}" stroke="{col}" stroke-width="1.6"/>')
            else:
                r = 4.8 if is_last else 3.0
                g_parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{col}" stroke-width="1.6"/>')
            if is_last:
                sol_s = f"{it.get('sol_practical_pct', 0.0):.0f}%"
                eng = str(it.get("bottleneck_engine") or "").lower()
                eng_tag = " [sfu]" if eng == "sfu" else ""
                lbl_str = f"{_trunc(it['name'], 28 if eng_tag else 32)} ({sol_s}{eng_tag})"
                tx, ty, anchor, (bx0, by0, bx1, by1) = _place_label(x, y, lbl_str)
                anchor_attr = ' text-anchor="end"' if anchor == "end" else ""
                leader = ""
                if abs(ty - y) > 18.0:
                    lx = bx0 if anchor == "start" else bx1
                    ly = (by0 + by1) / 2.0
                    leader = f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" stroke="{col}" stroke-width="0.9" stroke-opacity="0.45" stroke-dasharray="2 2"/>'
                g_parts.append(
                    f'{leader}'
                    f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1 - bx0:.1f}" height="{by1 - by0:.1f}" rx="3" fill="#FAF9F5" fill-opacity="0.92" stroke="#E7E5DF" stroke-width="0.6"/>'
                    f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="10.2" font-weight="500" fill="{col}"{anchor_attr}>{_esc(lbl_str)}</text>'
                )
        series_elems.append(f'<g class="rf-series" data-track="{tr_tag}" data-form="{fm_tag}">{"".join(g_parts)}</g>')

    u_note = " · Ring=Pre-hoc Unfused SOL" if has_unfused_marker else ""
    return f"""<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">
  <rect width="{W}" height="{H}" fill="#FAF9F5" rx="8"/>
  <text x="{pl}" y="20" font-size="12.5" font-weight="500" fill="#1F1E1D">{gpu_key.upper()} 2D Practical Roofline (HBM {hbm_prac:.2f} TB/s · BF16 {bf16_prac:.0f} / FP8 {fp8_prac:.0f} TF/s{u_note})</text>
  {''.join(grid_lines)}
  <polyline points="{roof_pts(fp8_prac)}" fill="none" stroke="#534AB7" stroke-width="1.6" stroke-dasharray="5 3"/>
  <polyline points="{roof_pts(bf16_prac)}" fill="none" stroke="#185FA5" stroke-width="1.8"/>
  <text x="{pl+pw-4}" y="{sy(fp8_prac)-5:.1f}" font-size="10" fill="#534AB7" text-anchor="end">FP8 practical roof ({fp8_prac:.0f} TF/s)</text>
  <text x="{pl+pw-4}" y="{sy(bf16_prac)-5:.1f}" font-size="10" fill="#185FA5" text-anchor="end">BF16 practical roof ({bf16_prac:.0f} TF/s)</text>
  {''.join(series_elems)}
  <text x="{pl + pw/2:.1f}" y="{H-8}" font-size="11" fill="#5F5E5A" text-anchor="middle">Arithmetic Intensity (FLOPs / Byte)</text>
  <text x="16" y="{pt + ph/2:.1f}" font-size="11" fill="#5F5E5A" text-anchor="middle" transform="rotate(-90 16 {pt + ph/2:.1f})">Achieved TF/s</text>
</svg>"""


def build_3d_overlap_svg(gpu_key: str, items: list[dict[str, Any]]) -> str:
    """Clean 3-bar overlap chart for 3D multi-GPU comm/hybrid kernels (no-overlap vs measured vs ideal floor)."""
    comm_items = [it for it in items if it.get("category") == "comm_3d"]
    if not comm_items:
        return ""
    row_h = 56
    W, H = 860, 44 + len(comm_items) * row_h
    bars = []
    has_serial = False
    for i, it in enumerate(comm_items):
        y = 38 + i * row_h
        r_cur = float(it.get("ratio_vs_practical_overlap") or 0.0)
        r_base = float(it.get("ratio_base") or max(r_cur, 1.0))
        u_pct = it.get("unfused_sol_pct")
        fgap = it.get("fusion_gap_pct")
        r_serial = (100.0 / float(u_pct)) if (u_pct is not None and float(u_pct) > 0.0 and fgap is not None and float(fgap) >= 15.0) else None
        max_r = max(2.0, r_base * 1.1, r_cur * 1.1, (r_serial * 1.08) if r_serial is not None else 0.0)
        bw = 420.0
        x0 = 264.0
        w_base = bw * min(1.0, r_base / max_r)
        w_cur = bw * min(1.0, r_cur / max_r)
        w_ideal = bw * min(1.0, 1.0 / max_r)
        col = SERIES_COLORS[i % len(SERIES_COLORS)]
        short_name = _esc(_trunc(it["name"], 36))
        tid_low = str(it.get("id") or it.get("name") or "").lower()
        raw_track = str(it.get("track") or ("backward_tol" if any(k in tid_low for k in ("bwd", "vjp", "train")) else "forward_0ulp")).lower()
        tr_tag = "bwd" if "backward" in raw_track else "fwd"
        is_pure_comm = any(k in tid_low for k in ("dist_p2p", "sharp_v4", "bwd_ll_sharp", "ep_tree")) and ("overlap" not in tid_low)
        fm_tag = "comm" if is_pure_comm else "fused3d"
        serial_line = ""
        if r_serial is not None:
            w_ser = bw * min(1.0, r_serial / max_r)
            serial_line = f'<line x1="{x0+w_ser:.1f}" y1="{y+2}" x2="{x0+w_ser:.1f}" y2="{y+40}" stroke="#5F5E5A" stroke-width="1.3" stroke-dasharray="3 3"/>'
            has_serial = True
        bars.append(
            f'<g class="ov-row" data-track="{tr_tag}" data-form="{fm_tag}">'
            f'<text x="16" y="{y+18}" font-size="11" font-weight="500" fill="#1F1E1D">{short_name}</text>'
            f'<text x="16" y="{y+34}" font-size="10" fill="#5F5E5A">{_esc(it["status"])} · {it.get("speedup", 1.0):.2f}x</text>'
            f'<rect x="{x0}" y="{y+6}" width="{w_base:.1f}" height="10" rx="3" fill="#D3D1C7"/>'
            f'<rect x="{x0}" y="{y+20}" width="{w_cur:.1f}" height="14" rx="3" fill="{col}" fill-opacity="0.82"/>'
            f'{serial_line}'
            f'<line x1="{x0+w_ideal:.1f}" y1="{y+2}" x2="{x0+w_ideal:.1f}" y2="{y+40}" stroke="#993C1D" stroke-width="1.5" stroke-dasharray="4 3"/>'
            f'<text x="{x0+bw+12}" y="{y+28}" font-size="11" fill="#1F1E1D">cur {r_cur:.2f}x (R0 {r_base:.2f}x)</text>'
            f'</g>'
        )
    s_note = " · Gray Dashed=Serial Unfused" if has_serial else ""
    return f"""<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">
  <rect width="{W}" height="{H}" fill="#FAF9F5" rx="8"/>
  <text x="16" y="22" font-size="12.5" font-weight="500" fill="#1F1E1D">{gpu_key.upper()} 3D Multi-GPU Overlap (Gray=R0 · Color=Current{s_note} · Terracotta Dashed=1.00x Ideal Floor)</text>
  {''.join(bars)}
</svg>"""


def write_round_report(
    gpu_key: str,
    gpu_spec: dict[str, Any],
    round_idx: int,
    items_eval: list[dict[str, Any]],
    verdict: str,
    out_dir: Path,
    render_png: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cleared = sum(1 for it in items_eval if it["status"] in CLEARED_STATUSES)
    total = len(items_eval)
    svg_2d = build_2d_roofline_svg(gpu_key, gpu_spec, items_eval)
    svg_3d = build_3d_overlap_svg(gpu_key, items_eval)

    svg_path = out_dir / f"{gpu_key}_r{round_idx}_roofline.svg"
    svg_path.write_text(svg_2d if any(it.get("category") != "comm_3d" for it in items_eval) else svg_3d, encoding="utf-8")

    rows = []
    for it in items_eval:
        sc = _status_badge_class(it["status"])
        if it.get("category") == "comm_3d":
            metric = f"{it.get('ratio_vs_practical_overlap', 0.0):.2f}x ideal" if it.get("ratio_vs_practical_overlap") else "pending"
        else:
            sp_val = it.get("sol_practical_pct")
            st_val = it.get("sol_theo_pct")
            if sp_val is None:
                metric = "pending"
            elif st_val is not None:
                metric = f"{float(sp_val):.1f}% prac (theo {float(st_val):.1f}%)"
            else:
                metric = f"{float(sp_val):.1f}% prac"
        u_pct = it.get("unfused_sol_pct")
        fgap = it.get("fusion_gap_pct")
        eng = it.get("bottleneck_engine")
        if eng:
            metric = f"{metric} [{eng}]"
        d_ratio = it.get("dram_traffic_ratio")
        if d_ratio is not None:
            metric = f"{metric} · traffic {float(d_ratio):.2f}x"
        if u_pct is not None:
            gap_s = f", gap {float(fgap):.0f}%" if fgap is not None else ""
            metric = f"{metric} · unfused {float(u_pct):.0f}%{gap_s}"
        fa_st = it.get("fusion_audit_status")
        fa_badge = ""
        if fa_st == "verified":
            fa_badge = ' <span class="b b-done">fusion_audit</span>'
        elif fa_st in ("failed", "missing_unfused_accounting"):
            fa_badge = ' <span class="b b-warn">fusion_audit</span>'
        elif it.get("category") in ("multi_serial", "onchip_coupled") and u_pct is None:
            fa_badge = ' <span class="b b-warn">no_unfused_acct</span>'
        rows.append(
            f'<tr><td>{_esc(it["name"])}</td><td>{_esc(metric)}</td><td>{float(it.get("speedup", 1.0)):.2f}x</td>'
            f'<td><span class="b {sc}">{_esc(it["status"])}</span>{fa_badge}</td><td>{_esc(it.get("reason", ""))}</td></tr>'
        )

    vc = "b-done" if verdict == "ALLOW_STOP" else ("b-err" if verdict == "FLOOR_INVALIDATED" else "b-open")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{gpu_key.upper()} Round {round_idx} Roofline Judge</title>
<style>
  body{{margin:0;padding:14px;background:#FAF9F5;color:#1F1E1D;font-family:-apple-system,BlinkMacSystemFont,sans-serif;}}
  .wrap{{max-width:900px;margin:0 auto;display:flex;flex-direction:column;gap:10px;}}
  .hd{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;}}
  .hd h1{{margin:0;font-size:15.5px;font-weight:500;}}
  .card{{background:#FFF;border:1px solid #E5E2D9;border-radius:9px;padding:10px;}}
  svg{{width:100%;height:auto;display:block;}}
  table{{width:100%;border-collapse:collapse;font-size:11.5px;}}
  th,td{{padding:5px 7px;border-bottom:1px solid #ECEAE4;text-align:left;}}
  th{{background:#F1EFE8;font-weight:500;}}
  .b{{font-size:10.5px;font-weight:500;padding:2px 8px;border-radius:99px;border:1px solid;white-space:nowrap;}}
  .b-done{{background:#E6F1FB;color:#0C447C;border-color:#85B7EB;}}
  .b-open{{background:#EEEDFE;color:#3C3489;border-color:#AFA9EC;}}
  .b-warn{{background:#FAEEDA;color:#633806;border-color:#EF9F27;}}
  .b-err{{background:#FAECE7;color:#712B13;border-color:#F0997B;}}
  .b-wait{{background:#F1EFE8;color:#444441;border-color:#B4B2A9;}}
</style></head><body><div class="wrap">
  <div class="hd">
    <h1>{gpu_key.upper()} · Round {round_idx} · Cleared {cleared}/{total}</h1>
    <span class="b {vc}">{verdict}</span>
  </div>
  {f'<div class="card">{svg_2d}</div>' if any(it.get("category") != "comm_3d" for it in items_eval) else ''}
  {f'<div class="card">{svg_3d}</div>' if svg_3d else ''}
  <div class="card"><table><thead><tr><th>Target</th><th>SOL / Overlap</th><th>Speedup</th><th>Status</th><th>Judge Reason</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
</div></body></html>"""

    html_path = out_dir / f"{gpu_key}_r{round_idx}_loop_judge.html"
    html_path.write_text(html, encoding="utf-8")
    png_info: dict[str, Any] = {"rendered": False, "png": None}
    if render_png:
        png_path = out_dir / f"{gpu_key}_r{round_idx}_loop_judge.png"
        png_info = render_png_from_html(html_path, png_path)
    return {"html": str(html_path), "svg": str(svg_path), "png": png_info.get("png"), "png_info": png_info}


def _load_window_state_meta(runs_dir: Path | None, tag: str) -> dict[str, Any]:
    """Read optional durable state_<tag>.json for live session lease & S3 gate telemetry."""
    if not runs_dir:
        return {}
    sp = runs_dir / f"state_{tag}.json"
    if not sp.is_file():
        return {}
    try:
        doc = json.loads(sp.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except Exception:
        return {}


def _classify_item_dims(it: dict[str, Any], tmeta: dict[str, Any], is_3d: bool) -> tuple[str, str]:
    tid_low = str(it.get("id") or it.get("name") or "").lower()
    raw_track = str(tmeta.get("track") or it.get("track") or ("backward_tol" if any(k in tid_low for k in ("bwd", "vjp", "train")) else "forward_0ulp")).lower()
    track = "bwd" if "backward" in raw_track else "fwd"
    if is_3d:
        is_pure_comm = any(k in tid_low for k in ("dist_p2p", "sharp_v4", "bwd_ll_sharp", "ep_tree")) and ("overlap" not in tid_low)
        form = "comm" if is_pure_comm else "fused3d"
    else:
        cat = str(tmeta.get("category") or it.get("category") or "single_2d")
        form = "single" if cat == "single_2d" else "fused"
    return track, form


def _compute_sota_pct(it: dict[str, Any], cur_pct: float) -> tuple[float | None, str]:
    ratio = it.get("ratio_vs_oss_sota")
    lib = str(it.get("oss_sota_lib") or "").strip()
    if ratio is None and isinstance(it.get("oss_sota"), dict):
        s_us = it["oss_sota"].get("lat_us")
        c_us = it.get("lat_cur_us")
        lib = str(it["oss_sota"].get("lib") or lib).strip()
        if s_us and c_us and float(s_us) > 0:
            ratio = float(c_us) / float(s_us)
    if ratio is None:
        return None, ""
    try:
        r_f = float(ratio)
        if r_f <= 0 or cur_pct <= 0:
            return None, ""
        sp = min(100.0, cur_pct * r_f)
        lbl = f"{lib or 'OSS SOTA'} ({r_f:.2f}x)"
        return round(sp, 1), lbl
    except (TypeError, ValueError):
        return None, ""


def _build_capsule_card(it: dict[str, Any], track: str, form: str, is_3d: bool) -> str:
    name = str(it.get("name") or it.get("id") or "")
    sp = float(it.get("speedup", 1.0) or 1.0)
    traj = it.get("trajectory") or []
    u_pct = it.get("unfused_sol_pct")
    if is_3d:
        r_cur = float(it.get("ratio_vs_practical_overlap") or 1.0)
        r_traj0 = next((float(p["ratio"]) for p in traj if p.get("ratio") is not None), None)
        r_base = float(it.get("ratio_base") or r_traj0 or (r_cur * sp if sp > 1.0 else r_cur))
        new_p = min(100.0, (100.0 / r_cur) if r_cur > 0 else 0.0)
        old_p = min(100.0, (100.0 / r_base) if r_base > 0 else new_p)
        val_txt = f"{r_base:.2f}x -> {r_cur:.2f}x"
        f_tag = '<span class="b b-wait">Comm</span>' if form == "comm" else '<span class="b b-fuse">3D Fused</span>'
    else:
        new_p = min(100.0, float(it.get("sol_practical_pct") or 0.0))
        r0_p = next((float(p["sol_practical_pct"]) for p in traj if p.get("sol_practical_pct") is not None), new_p)
        old_p = min(100.0, r0_p)
        val_txt = f"{old_p:.0f}% -> {new_p:.0f}%"
        f_tag = '<span class="b b-wait">Single</span>' if form == "single" else '<span class="b b-fuse">Fused</span>'
    t_tag = '<span class="b b-done">Fwd 0-ULP</span>' if track == "fwd" else '<span class="b b-open">Bwd</span>'
    u_mark = f'<i class="c-unfused" style="left:{min(99.0, float(u_pct)):.1f}%" title="Unfused SOL {float(u_pct):.0f}%"></i>' if u_pct is not None else ""
    sota_pct, sota_lbl = _compute_sota_pct(it, new_p)
    s_mark = f'<i class="c-sota" style="left:{min(99.0, float(sota_pct)):.1f}%" title="OSS SOTA: {_esc(sota_lbl)}"></i>' if sota_pct is not None else ""
    s_row = f'<div class="r-sub"><b>SOTA:</b> {_esc(sota_lbl)}</div>' if sota_lbl else ""
    return (
        f'<div class="mcard" data-track="{track}" data-form="{form}">'
        f'<div class="mc-top"><span class="mc-nm">{_esc(_trunc(name, 42))}</span>'
        f'<span class="mc-r">{t_tag}{f_tag}<b class="mc-sp">{sp:.2f}x</b></span></div>'
        f'<div class="cbar-row"><div class="ctrack"><i class="c-new" style="width:{new_p:.1f}%"></i>'
        f'<i class="c-old" style="width:{old_p:.1f}%"></i>{u_mark}{s_mark}</div>'
        f'<span class="cval">{_esc(val_txt)}</span></div>{s_row}</div>'
    )


def render_live_board(
    live_dir: Path | None,
    out_path: Path,
    cfg: dict[str, Any] | None = None,
    plan_doc: dict[str, Any] | None = None,
    render_png: bool = False,
    board_json_path: Path | None = None,
) -> dict[str, Any]:
    """Render architecture-switchable multi-session Command Board with WebGL 3D & dual filters.

    Supports either canonical single-source ``board_json_path`` (emitted by
    ``tools.sol_opt export-board``) or legacy ``live_dir/*_latest_summary.json``.
    """
    from kernel_sol_opt.sol import load_gpu_specs

    specs_doc = load_gpu_specs()
    gpu_specs_map: dict[str, dict[str, Any]] = specs_doc.get("gpus", {})

    board_doc: dict[str, Any] | None = None
    eff_bjp = board_json_path
    if eff_bjp is None and cfg and (cfg.get("paths") or {}).get("board_json"):
        bp = Path(cfg.get("_base_dir", "."))
        cand = Path(str(cfg["paths"]["board_json"]))
        cand = cand if cand.is_absolute() else (bp / cand).resolve()
        if cand.is_file():
            eff_bjp = cand
    if eff_bjp is not None and eff_bjp.is_file():
        board_doc = json.loads(eff_bjp.read_text(encoding="utf-8"))

    runs_dir: Path | None = None
    if cfg and cfg.get("paths", {}).get("runs_dir"):
        base_dir = Path(cfg.get("_base_dir", "."))
        rp = Path(str(cfg["paths"]["runs_dir"]))
        runs_dir = rp if rp.is_absolute() else (base_dir / rp).resolve()
    elif live_dir is not None and live_dir.parent.is_dir():
        runs_dir = live_dir.parent

    windows: list[dict[str, Any]] = []
    if cfg and cfg.get("windows"):
        for w in cfg["windows"]:
            windows.append(
                {
                    "tag": str(w["tag"]),
                    "title": str(w.get("title") or w["tag"]),
                    "gpus": [str(g).lower() for g in (w.get("gpus") or [])],
                    "depends_windows": [str(x) for x in (w.get("depends_windows") or [])],
                    "targets": {str(t["id"]): dict(t) for t in (w.get("targets") or []) if isinstance(t, dict) and t.get("id")},
                }
            )
    elif live_dir is not None and live_dir.is_dir():
        for sub in sorted(live_dir.iterdir()):
            if sub.is_dir() and list(sub.glob("*_latest_summary.json")):
                windows.append({"tag": sub.name, "title": sub.name, "gpus": [], "depends_windows": [], "targets": {}})

    if plan_doc is None and cfg and (cfg.get("paths") or {}).get("plan_path"):
        bp = Path(cfg.get("_base_dir", "."))
        pp = Path(str(cfg["paths"]["plan_path"]))
        pp = pp if pp.is_absolute() else (bp / pp).resolve()
        if pp.is_file():
            try:
                plan_doc = json.loads(pp.read_text(encoding="utf-8"))
            except Exception:
                plan_doc = None

    plan_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(plan_doc, dict):
        for c in plan_doc.get("candidates_ordered") or []:
            if isinstance(c, dict) and c.get("id"):
                plan_by_id[str(c["id"])] = c
        for s in plan_doc.get("shared_modules") or []:
            if isinstance(s, dict) and s.get("id") and str(s["id"]) not in plan_by_id:
                plan_by_id[str(s["id"])] = s

    total_cleared = 0
    total_items = 0
    s3_passed_wins = 0
    seen_target_ids: set[tuple[str, str]] = set()
    status_by_tid: dict[tuple[str, str], str] = {}

    per_gpu: dict[str, dict[str, Any]] = {}
    def _ensure_gpu(gkey: str) -> dict[str, Any]:
        return per_gpu.setdefault(
            gkey,
            {"gpu": gkey, "windows": [], "rows": [], "items2d": [], "items3d": [], "cleared": 0, "total": 0},
        )

    if isinstance(board_doc, dict) and isinstance(board_doc.get("gpus"), dict):
        # Hydrate directly from canonical single-source board.json (zero stale live_dir drift)
        for gkey_raw, gdata in board_doc["gpus"].items():
            gkey = str(gkey_raw).lower()
            gb = _ensure_gpu(gkey)
            for wc in gdata.get("windows") or []:
                s3_ok = bool(wc.get("s3_passed", False))
                if s3_ok:
                    s3_passed_wins += 1
                gb["windows"].append(
                    {
                        "title": str(wc.get("title") or wc.get("tag") or "window"),
                        "cleared": int(wc.get("cleared", 0) or 0),
                        "total": int(wc.get("total", 0) or 0),
                        "round": int(wc.get("rounds", 0) or 0),
                        "holder": _trunc(str(wc.get("holder") or "idle"), 18),
                        "s3_ok": s3_ok,
                        "deps": list(wc.get("depends_windows") or []),
                    }
                )
            for t in gdata.get("targets") or []:
                tid = str(t.get("id") or "")
                is3 = str(t.get("dim", "2D")).upper() == "3D" or str(t.get("category", "")) == "comm_3d"
                st = str(t.get("judge_status") or t.get("state") or "QUEUED")
                seen_target_ids.add((gkey, tid))
                status_by_tid[(gkey, tid)] = st
                cleared = bool(t.get("cleared", False)) or (st in CLEARED_STATUSES)
                if st != "PLANNED":
                    gb["total"] += 1
                    total_items += 1
                    if cleared:
                        gb["cleared"] += 1
                        total_cleared += 1
                track = "bwd" if "backward" in str(t.get("track", "")).lower() else "fwd"
                sk = str(t.get("source_kind") or "")
                form = ("comm" if str(t.get("bucket", "")) == "comm" else "fused3d") if is3 else ("fused" if ("fuse" in sk or "fuse" in tid.lower() or str(t.get("category", "")) == "onchip_coupled") else "single")
                traj = list(t.get("trajectory") or [])
                tstr = (
                    " -> ".join(f"{p.get('label', 'R')}:{float(p['ratio']):.2f}x" for p in traj if p.get("ratio") is not None)
                    if is3
                    else " -> ".join(f"{p.get('label', 'R')}:{float(p['sol_practical_pct']):.0f}%" for p in traj if p.get("sol_practical_pct") is not None)
                ) or st
                gb["rows"].append(
                    {
                        "id": tid,
                        "name": str(t.get("name") or tid),
                        "window": str(t.get("window") or "planned"),
                        "dim": "3D" if is3 else "2D",
                        "track": track,
                        "form": form,
                        "is_fuse": "fuse" in sk or "fuse" in tid.lower() or form in ("fused", "fused3d"),
                        "bucket": str(t.get("bucket") or ("fused_3d" if is3 else "base")),
                        "priority": str(t.get("priority") or "P1").upper(),
                        "models": list(t.get("models") or []),
                        "trajectory": tstr,
                        "speedup": float(t.get("best_speedup", 1.0) or 1.0),
                        "status": st,
                        "cleared": cleared,
                        "reason": _trunc(str(t.get("gap_note") or ""), 90),
                    }
                )
                if t.get("final_metric") is not None:
                    rec = {
                        "id": tid,
                        "name": str(t.get("name") or tid),
                        "status": st,
                        "speedup": float(t.get("best_speedup", 1.0) or 1.0),
                        "unfused_sol_pct": t.get("unfused_sol_pct"),
                        "trajectory": traj,
                        "track": "backward_tol" if track == "bwd" else "forward_0ulp",
                        "_track": track,
                        "_form": form,
                    }
                    sota = t.get("oss_sota") if isinstance(t.get("oss_sota"), dict) else {}
                    if sota.get("ratio") is not None:
                        rec["ratio_vs_oss_sota"] = float(sota["ratio"])
                    if sota.get("lib"):
                        rec["oss_sota_lib"] = str(sota["lib"])
                    if sota.get("lat_us") is not None:
                        rec["oss_sota_us"] = float(sota["lat_us"])
                    if is3:
                        rec["ratio_vs_practical_overlap"] = float(t["final_metric"])
                        if t.get("r0_metric") is not None:
                            rec["ratio_base"] = float(t["r0_metric"])
                        gb["items3d"].append(rec)
                    else:
                        rec["sol_practical_pct"] = float(t["final_metric"])
                        gb["items2d"].append(rec)
        if plan_doc is None and board_doc.get("couplings_2d_to_3d"):
            plan_doc = {"gpu": next(iter(per_gpu), "b200"), "couplings_2d_to_3d": board_doc["couplings_2d_to_3d"], "candidates_ordered": []}
        windows = []

    for w in windows:
        tag = w["tag"]
        title = w["title"]
        d = (live_dir / tag) if live_dir is not None else Path("/nonexistent")
        st_doc = _load_window_state_meta(runs_dir, tag)
        lease = st_doc.get("lease") if isinstance(st_doc.get("lease"), dict) else {}
        st_sum = st_doc.get("summary") if isinstance(st_doc.get("summary"), dict) else {}
        s3_ok = bool(st_sum.get("s3_passed", False))
        if s3_ok:
            s3_passed_wins += 1
        holder = _trunc(str(lease.get("holder") or lease.get("session_id") or "").strip() or "idle", 18)

        sums: list[dict[str, Any]] = []
        if d.is_dir():
            for fp in sorted(d.glob("*_latest_summary.json")):
                try:
                    sums.append(json.loads(fp.read_text(encoding="utf-8")))
                except Exception:
                    continue

        if not sums:
            for g in (w["gpus"] or ["default"]):
                _ensure_gpu(g)["windows"].append({"title": title, "cleared": 0, "total": 0, "round": 0, "holder": holder, "s3_ok": s3_ok, "deps": w["depends_windows"]})
            continue

        for s in sums:
            gkey = str(s.get("gpu") or (w["gpus"][0] if w["gpus"] else "default")).lower()
            gb = _ensure_gpu(gkey)
            wc, wt = 0, 0
            for it in s.get("items", []):
                wt += 1
                tid = str(it.get("id") or it.get("name") or "")
                seen_target_ids.add((gkey, tid))
                st = str(it.get("status", "OPEN"))
                status_by_tid[(gkey, tid)] = st
                if st in CLEARED_STATUSES:
                    wc += 1
                cat = str(it.get("category", "single_2d"))
                is3 = cat == "comm_3d"
                tmeta = w["targets"].get(tid) or {}
                track, form = _classify_item_dims(it, tmeta, is3)
                rec = dict(it)
                rec["track"] = "backward_tol" if track == "bwd" else "forward_0ulp"
                rec["_track"] = track
                rec["_form"] = form
                (gb["items3d"] if is3 else gb["items2d"]).append(rec)

                traj = it.get("trajectory", [])
                if is3:
                    tstr = " -> ".join(f"{p['label']}:{float(p['ratio']):.2f}x" for p in traj if p.get("ratio") is not None) or "pending"
                else:
                    tstr = " -> ".join(f"{p['label']}:{float(p['sol_practical_pct']):.0f}%" for p in traj if p.get("sol_practical_pct") is not None) or "pending"

                pmeta = plan_by_id.get(tid) or {}
                src_kind = str(pmeta.get("source_kind") or ("fusion" if "fuse" in tid.lower() else ("3d" if is3 else "2d")))
                gb["rows"].append(
                    {
                        "id": tid,
                        "name": str(it.get("name") or tid),
                        "window": tag,
                        "dim": "3D" if is3 else "2D",
                        "track": track,
                        "form": form,
                        "is_fuse": "fusion" in src_kind or "fuse" in tid.lower() or form in ("fused", "fused3d"),
                        "bucket": str(pmeta.get("bucket") or ("fused_3d" if is3 else ("models" if tmeta.get("layer") == "model_exclusive" else "base"))),
                        "priority": str(it.get("priority") or tmeta.get("priority") or pmeta.get("priority") or "P1").upper(),
                        "models": list(pmeta.get("models") or []),
                        "trajectory": tstr,
                        "speedup": float(it.get("speedup", 1.0) or 1.0),
                        "status": st,
                        "cleared": st in CLEARED_STATUSES,
                        "reason": _trunc(it.get("reason") or "", 90),
                    }
                )
            gb["cleared"] += wc
            gb["total"] += wt
            total_cleared += wc
            total_items += wt
            gb["windows"].append(
                {
                    "title": title,
                    "cleared": wc,
                    "total": wt,
                    "round": int(s.get("round", 0) or 0),
                    "holder": holder,
                    "s3_ok": s3_ok,
                    "deps": w["depends_windows"],
                }
            )

    planned_pending = 0
    if isinstance(plan_doc, dict):
        pgpu = str(plan_doc.get("gpu") or (next(iter(per_gpu)) if per_gpu else "b200")).lower()
        gb = _ensure_gpu(pgpu)
        for c in plan_doc.get("candidates_ordered") or []:
            cid = str(c.get("id") or "")
            if not cid or (pgpu, cid) in seen_target_ids:
                continue
            planned_pending += 1
            is3 = str(c.get("category", "single_2d")) == "comm_3d"
            src_kind = str(c.get("source_kind") or "")
            gb["rows"].append(
                {
                    "id": cid,
                    "name": str(c.get("name") or cid),
                    "window": "planned",
                    "dim": "3D" if is3 else "2D",
                    "track": "bwd" if "backward" in str(c.get("track", "")).lower() else "fwd",
                    "form": "fused3d" if is3 else ("fused" if "fusion" in src_kind else "single"),
                    "is_fuse": "fusion" in src_kind or "fuse" in cid.lower(),
                    "bucket": str(c.get("bucket") or "base"),
                    "priority": str(c.get("priority") or "P1").upper(),
                    "models": list(c.get("models") or []),
                    "trajectory": "PLANNED",
                    "speedup": 1.0,
                    "status": "PLANNED",
                    "cleared": False,
                    "reason": _trunc(c.get("gap_note") or "", 90),
                }
            )

    if not per_gpu:
        _ensure_gpu("b200")
    gpu_keys = list(per_gpu.keys())

    # Pre-serialize WebGL 3D points per GPU for interactive rotatable 3D Roofline
    gl3_data: dict[str, list[dict[str, Any]]] = {}
    kpi_html: list[str] = []
    gbtn_html: list[str] = []
    panes_html: list[str] = []

    coupling_rows = ""
    if isinstance(plan_doc, dict) and plan_doc.get("couplings_2d_to_3d"):
        c_gpu = str(plan_doc.get("gpu") or gpu_keys[0]).lower()
        c_trs = []
        for cp in plan_doc["couplings_2d_to_3d"]:
            f2, t3 = str(cp.get("from_2d") or ""), str(cp.get("to_3d") or "")
            s2, s3 = status_by_tid.get((c_gpu, f2), "PLANNED"), status_by_tid.get((c_gpu, t3), "PLANNED")
            needs = (s2 in CLEARED_STATUSES) and (s3 not in CLEARED_STATUSES)
            cbadge = '<span class="b b-warn">RECHECK 3D</span>' if needs else '<span class="b b-done">SYNCED</span>'
            c_trs.append(
                f'<tr><td class="mono">{_esc(f2)} <span class="b {_status_badge_class(s2)}">{_esc(s2)}</span></td>'
                f'<td class="mono">{_esc(t3)} <span class="b {_status_badge_class(s3)}">{_esc(s3)}</span></td>'
                f'<td>{cbadge}</td><td>{_esc(cp.get("reason") or "")}</td></tr>'
            )
        coupling_rows = (
            '<div class="card"><div class="sh"><b>2D -> 3D Coupling Recheck Monitor</b></div>'
            '<table><thead><tr><th>Upstream 2D</th><th>Downstream 3D</th><th>Coupling</th><th>Reason</th></tr></thead>'
            f'<tbody>{"".join(c_trs)}</tbody></table></div>'
        )

    for idx, gkey in enumerate(gpu_keys):
        gb = per_gpu[gkey]
        gspec = gpu_specs_map.get(gkey) or next(iter(gpu_specs_map.values()))
        act = " active" if idx == 0 else ""
        show = " show" if idx == 0 else ""
        n2, n3 = len(gb["items2d"]), len(gb["items3d"])
        kpi_html.append(
            f'<button type="button" class="kpi{act}" data-gpu="{_esc(gkey)}">'
            f'<div class="kpi-top"><span class="kpi-g">{_esc(gkey.upper())}</span>'
            f'<span class="b {"b-done" if (gb["total"] > 0 and gb["cleared"] == gb["total"]) else "b-open"}">{gb["cleared"]}/{gb["total"]}</span></div>'
            f'<div class="kpi-sub">2D {n2} · 3D {n3} · Rows {len(gb["rows"])}</div></button>'
        )
        gbtn_html.append(f'<button type="button" class="gbtn{act}" data-gpu="{_esc(gkey)}">{_esc(gkey.upper())}</button>')

        # Window cards for this GPU
        wcards = []
        for wc in gb["windows"]:
            pct = int(round((wc["cleared"] / wc["total"]) * 100.0)) if wc["total"] > 0 else 0
            s2c = "b-done" if (wc["total"] > 0 and wc["cleared"] == wc["total"]) else "b-open"
            s3c = "b-done" if wc["s3_ok"] else "b-wait"
            dep = f'<span class="w-dep">after {_esc(",".join(wc["deps"]))}</span>' if wc["deps"] else ""
            wcards.append(
                f'<div class="wcard"><div class="wc-top"><span class="wc-title">{_esc(wc["title"])}</span>'
                f'<span class="b {s2c}">Cleared {wc["cleared"]}/{wc["total"]}</span></div>'
                f'<div class="wc-bar"><i style="width:{pct}%"></i></div>'
                f'<div class="wc-meta"><span>R{wc["round"]}</span><span>Session: {_esc(wc["holder"])}</span>'
                f'<span class="b {s3c}">S3 {"PASS" if wc["s3_ok"] else "PENDING"}</span>{dep}</div></div>'
            )

        # Tab 1 candidate rows
        r_trs = []
        for r in gb["rows"]:
            sc = "b-wait" if r["status"] == "PLANNED" else _status_badge_class(r["status"])
            p_cls = "b-err" if r["priority"] == "P0" else "b-warn"
            m_chips = "".join(f'<span class="mchip">{_esc(m)}</span>' for m in r["models"][:7]) or '<span class="muted">-</span>'
            fb = ' <span class="b b-fuse">FUSE</span>' if r["is_fuse"] else ""
            r_trs.append(
                f'<tr data-dim="{r["dim"]}" data-fuse="{"1" if r["is_fuse"] else "0"}" data-prio="{_esc(r["priority"])}" data-cleared="{"1" if r["cleared"] else "0"}">'
                f'<td><span class="b {p_cls}">{_esc(r["priority"])}</span> <span class="dir-tag">{_esc(r["bucket"])}/</span> '
                f'<b>{_esc(_trunc(r["name"], 42))}</b>{fb}<div class="r-sub">{_esc(r["reason"])}</div></td>'
                f'<td>{m_chips}</td><td class="mono">{_esc(r["window"])}</td>'
                f'<td class="mono">{_esc(r["trajectory"])}</td><td class="mono">{r["speedup"]:.2f}x</td>'
                f'<td><span class="b {sc}">{_esc(r["status"])}</span></td></tr>'
            )

        # Tab 2: 2D Roofline SVG + Dual Filter + 3-line Capsule Cards
        c2_f = sum(1 for x in gb["items2d"] if x["_track"] == "fwd")
        c2_b = sum(1 for x in gb["items2d"] if x["_track"] == "bwd")
        c2_s = sum(1 for x in gb["items2d"] if x["_form"] == "single")
        c2_u = sum(1 for x in gb["items2d"] if x["_form"] == "fused")
        fbar2 = (
            '<div class="fbar" data-scope="r2d">'
            f'<div class="fgrp"><span class="flbl">Track:</span><button type="button" class="fchip active" data-tk="all">All ({n2})</button>'
            f'<button type="button" class="fchip" data-tk="fwd">Fwd 0-ULP ({c2_f})</button>'
            f'<button type="button" class="fchip fc-p" data-tk="bwd">Bwd ({c2_b})</button></div>'
            f'<div class="fgrp"><span class="flbl">Form:</span><button type="button" class="fchip active" data-fm="all">All</button>'
            f'<button type="button" class="fchip" data-fm="single">Single ({c2_s})</button>'
            f'<button type="button" class="fchip fc-r" data-fm="fused">Fused ({c2_u})</button></div></div>'
        )
        svg2 = build_2d_roofline_svg(gkey, gspec, gb["items2d"]) if gb["items2d"] else '<div class="muted">No 2D round snapshots yet.</div>'
        cards2 = "".join(_build_capsule_card(it, it["_track"], it["_form"], is_3d=False) for it in gb["items2d"])

        # Tab 3: Rotatable WebGL 3D Roofline + Fallback 2D SVG + Dual Filter + Cards + Coupling
        c3_f = sum(1 for x in gb["items3d"] if x["_track"] == "fwd")
        c3_b = sum(1 for x in gb["items3d"] if x["_track"] == "bwd")
        c3_c = sum(1 for x in gb["items3d"] if x["_form"] == "comm")
        c3_u = sum(1 for x in gb["items3d"] if x["_form"] == "fused3d")
        fbar3 = (
            '<div class="fbar" data-scope="r3d">'
            f'<div class="fgrp"><span class="flbl">Track:</span><button type="button" class="fchip active" data-tk="all">All ({n3})</button>'
            f'<button type="button" class="fchip" data-tk="fwd">Fwd 0-ULP ({c3_f})</button>'
            f'<button type="button" class="fchip fc-p" data-tk="bwd">Bwd ({c3_b})</button></div>'
            f'<div class="fgrp"><span class="flbl">Form:</span><button type="button" class="fchip active" data-fm="all">All</button>'
            f'<button type="button" class="fchip" data-fm="comm">Pure Comm ({c3_c})</button>'
            f'<button type="button" class="fchip fc-r" data-fm="fused3d">3D Fused ({c3_u})</button></div></div>'
        )
        svg3 = build_3d_overlap_svg(gkey, gb["items3d"]) if gb["items3d"] else '<div class="muted">No 3D multi-GPU snapshots yet.</div>'
        cards3 = "".join(_build_capsule_card(it, it["_track"], it["_form"], is_3d=True) for it in gb["items3d"])

        pts3: list[dict[str, Any]] = []
        for i3, it3 in enumerate(gb["items3d"]):
            r_cur = float(it3.get("ratio_vs_practical_overlap") or 1.0)
            sp3 = float(it3.get("speedup", 1.0) or 1.0)
            t3 = it3.get("trajectory") or []
            r_t0 = next((float(p["ratio"]) for p in t3 if p.get("ratio") is not None), None)
            r_base = float(it3.get("ratio_base") or r_t0 or (r_cur * sp3 if sp3 > 1.0 else r_cur))
            eff_new = min(105.0, (100.0 / r_cur) if r_cur > 0 else 50.0)
            eff_old = min(105.0, (100.0 / r_base) if r_base > 0 else eff_new)
            s_pct, _ = _compute_sota_pct(it3, eff_new)
            # Spread points cleanly across (x=AI/compute, y=comm intensity) plane
            px = 0.24 + (i3 % 3) * 0.28
            py = 0.74 if it3["_form"] == "comm" else (0.36 + (i3 % 2) * 0.28)
            pts3.append(
                {
                    "id": str(it3.get("id") or f"c3_{i3}"),
                    "name": _trunc(str(it3.get("name") or ""), 28),
                    "track": it3["_track"],
                    "form": it3["_form"],
                    "bound": "comm" if it3["_form"] == "comm" or py > 0.58 else "compute",
                    "px": round(px, 3),
                    "py": round(py, 3),
                    "pzOld": round(eff_old / 100.0, 3),
                    "pz": round(eff_new / 100.0, 3),
                    "unfusedPct": float(it3["unfused_sol_pct"]) if it3.get("unfused_sol_pct") is not None else None,
                    "sotaPct": s_pct,
                }
            )
        gl3_data[gkey] = pts3

        spec_line = (
            f'<b>{_esc(gkey.upper())} Hardware Roofs:</b> '
            f'HBM {float(gspec.get("hbm_bw_practical_tb_s", gspec["hbm_bw_tb_s"])):.2f} TB/s · '
            f'BF16 {float(gspec.get("bf16_tc_practical_tflops", gspec["bf16_tc_tflops"])):.0f} TF/s · '
            f'FP8 {float(gspec.get("fp8_tc_practical_tflops", gspec["fp8_tc_tflops"])):.0f} TF/s'
        )
        panes_html.append(
            f'<div class="arch-pane{show}" data-arch="{_esc(gkey)}">'
            f'<div class="spec-strip">{spec_line}</div>'
            f'<div class="wgrid">{"".join(wcards) if wcards else "<div class=wcard>No active windows.</div>"}</div>'
            f'<div class="subp show" data-sub="matrix"><div class="card">'
            f'<div class="chips rchips" style="margin-bottom:6px">'
            f'<button type="button" class="fchip active" data-rf="all">All ({len(gb["rows"])})</button>'
            f'<button type="button" class="fchip" data-rf="P0">P0 Only</button>'
            f'<button type="button" class="fchip" data-rf="2D">2D</button>'
            f'<button type="button" class="fchip" data-rf="3D">3D</button>'
            f'<button type="button" class="fchip fc-r" data-rf="fuse">Fuse</button>'
            f'<button type="button" class="fchip" data-rf="open">Open / Planned</button>'
            f'<button type="button" class="fchip" data-rf="cleared">Cleared</button></div>'
            f'<table><thead><tr><th>Candidate &amp; Gap</th><th>Models</th><th>Window</th><th>R0 -&gt; RN</th><th>Speedup</th><th>Status</th></tr></thead>'
            f'<tbody>{"".join(r_trs) if r_trs else "<tr><td colspan=6 class=muted>No candidates yet.</td></tr>"}</tbody></table></div></div>'
            f'<div class="subp" data-sub="roof2d">{fbar2}<div class="card">{svg2}</div>'
            f'<div class="card"><div class="bar-leg"><span><i class="sw-old"></i>R0</span><span><i class="sw-new"></i>Current</span>'
            f'<span><i class="sw-un"></i>Unfused SOL</span><span><i class="sw-sota"></i>OSS SOTA</span><span>Full Bar = 100% Fused SOL</span></div>'
            f'<div class="mgrid">{cards2 or "<div class=muted>No 2D items yet.</div>"}</div></div></div>'
            f'<div class="subp" data-sub="roof3d">{fbar3}'
            f'<div class="card"><div class="rot-bar"><div class="chips">'
            f'<button type="button" class="fchip active rot-btn" data-preset="iso">3D Iso</button>'
            f'<button type="button" class="fchip rot-btn" data-preset="comm">Comm Plane</button>'
            f'<button type="button" class="fchip rot-btn" data-preset="hbm">HBM Plane</button></div>'
            f'<span class="muted">Drag to rotate · Scroll to zoom · Gray=R0 -> Color=Current · Purple Ring=Unfused · Coral Dot=SOTA</span></div>'
            f'<div class="gl-wrap"><canvas class="gl3-canvas" data-gpu="{_esc(gkey)}"></canvas><div class="gl3-hud" data-gpu="{_esc(gkey)}"></div></div></div>'
            f'<div class="card">{svg3}</div>'
            f'<div class="card"><div class="bar-leg"><span><i class="sw-old"></i>R0</span><span><i class="sw-new"></i>Current</span>'
            f'<span><i class="sw-un"></i>Unfused Serial</span><span><i class="sw-sota"></i>NCCL SOTA</span><span>Full Bar = 1.00x Ideal 3D Overlap</span></div>'
            f'<div class="mgrid">{cards3 or "<div class=muted>No 3D items yet.</div>"}</div></div>{coupling_rows}</div></div>'
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    overall_pct = int(round((total_cleared / total_items) * 100.0)) if total_items > 0 else 0
    project_name = str((cfg or {}).get("project", {}).get("name") or (plan_doc or {}).get("package") or "Kernel SOL Campaign")
    gl3_json = json.dumps(gl3_data, ensure_ascii=True)

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <meta name="use-iframe" content="true" />
  <meta name="html-box-height-mode" content="auto" />
  <meta name="description" content="Architecture-switchable Kernel SOL Command Board with 2D/3D dual filters, 3-line progress bars, and rotatable WebGL 3D Roofline." />
  <title>{_esc(project_name)} · Multi-Window SOL Live Board</title>
  <style>
    :root {{
      --bg:#FAF9F5; --card:#FFFFFF; --ink:#1F1E1D; --sub:#5F5E5A; --line:#D3D1C7; --line2:#E5E2D9;
      --b50:#E6F1FB; --b200:#85B7EB; --b600:#185FA5; --b800:#0C447C;
      --p50:#EEEDFE; --p200:#AFA9EC; --p600:#534AB7; --p800:#3C3489;
      --c50:#FAECE7; --c200:#F0997B; --c600:#993C1D; --c800:#712B13;
      --a50:#FAEEDA; --a200:#EF9F27; --a600:#854F0B; --a800:#633806;
      --r50:#FBEAF0; --r200:#ED93B1; --r600:#993556; --r800:#72243E;
      --g50:#F1EFE8; --g200:#B4B2A9; --g600:#5F5E5A; --g800:#2C2C2A;
    }}
    *{{box-sizing:border-box;margin:0;padding:0}}
    body{{margin:0;padding:10px 12px;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;line-height:1.36;width:100%;max-width:100%}}
    .wrap{{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:8px;min-width:0}}
    .hdr{{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:6px}}
    .hdr h1{{font-size:15.5px;font-weight:500}}
    .hdr-meta{{display:flex;align-items:center;gap:8px;font-size:11px;color:var(--sub);flex-wrap:wrap}}
    .kpi-strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:6px}}
    .kpi{{background:var(--card);border:1.2px solid var(--line);border-radius:8px;padding:6.5px 9px;display:flex;flex-direction:column;gap:3px;cursor:pointer;text-align:left;font-family:inherit}}
    .kpi.active{{border-color:var(--b600);background:var(--b50);border-width:1.6px}}
    .kpi-top{{display:flex;justify-content:space-between;align-items:center;gap:4px}}
    .kpi-g{{font-size:11.5px;font-weight:500;color:var(--ink)}}
    .kpi-sub{{font-size:9.8px;color:var(--sub)}}
    .tabs{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;padding-bottom:6px;border-bottom:1px solid var(--line)}}
    .tbtns,.gtabs,.chips{{display:flex;flex-wrap:wrap;gap:4px;align-items:center}}
    .tbtn{{font-size:11px;font-weight:500;padding:3.5px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--g800);cursor:pointer;font-family:inherit}}
    .tbtn.active{{background:var(--p600);color:#FFF;border-color:var(--p600)}}
    .gbtn{{font-size:10.4px;font-weight:500;padding:3px 8.5px;border-radius:6px;border:1px solid var(--line);background:var(--g50);color:var(--g800);cursor:pointer;font-family:inherit}}
    .gbtn.active{{background:var(--g800);color:#FFF;border-color:var(--g800)}}
    .arch-pane{{display:none;flex-direction:column;gap:8px}}.arch-pane.show{{display:flex}}
    .spec-strip{{background:var(--g50);border:1px solid var(--line2);border-radius:7px;padding:5px 9px;font-size:10.5px;color:var(--g800)}}
    .wgrid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:7px}}
    .wcard{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:7px 9px;display:flex;flex-direction:column;gap:5px}}
    .wc-top{{display:flex;justify-content:space-between;align-items:center;gap:6px}}
    .wc-title{{font-size:11.5px;font-weight:500}}
    .wc-bar{{height:5px;background:var(--g50);border-radius:99px;overflow:hidden;border:1px solid var(--line2)}}
    .wc-bar i{{display:block;height:100%;background:var(--b600)}}
    .wc-meta{{display:flex;flex-wrap:wrap;gap:4px 8px;font-size:10px;color:var(--sub);align-items:center}}
    .w-dep{{font-size:9.5px;color:var(--p800);background:var(--p50);padding:0.5px 5px;border-radius:4px;border:1px solid var(--p200)}}
    .subp{{display:none;flex-direction:column;gap:8px}}.subp.show{{display:flex}}
    .fbar{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px 10px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 9px}}
    .fgrp{{display:flex;flex-wrap:wrap;align-items:center;gap:4px}}
    .flbl{{font-size:10px;font-weight:500;color:var(--sub)}}
    .fchip{{font-size:10px;font-weight:500;padding:2px 7.5px;border-radius:99px;border:1px solid var(--line);background:var(--bg);color:var(--sub);cursor:pointer;font-family:inherit}}
    .fchip.active{{background:var(--b600);color:#FFF;border-color:var(--b600)}}
    .fchip.fc-p.active{{background:var(--p600);border-color:var(--p600)}}
    .fchip.fc-r.active{{background:var(--r600);border-color:var(--r600)}}
    .card{{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:9px 10px;overflow-x:auto}}
    .sh{{font-size:12px;margin-bottom:6px}}
    .rot-bar{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px}}
    .gl-wrap{{position:relative;width:100%;height:280px;border-radius:8px;overflow:hidden;border:1px solid var(--line2);background:#FAF9F5}}
    .gl3-canvas{{width:100%;height:100%;display:block;cursor:grab}}
    .gl3-hud{{position:absolute;inset:0;pointer-events:none;overflow:hidden}}
    .ax3d{{position:absolute;transform:translate(-50%,-50%);font-size:10px;font-weight:500;background:rgba(250,249,245,.86);padding:1px 4px;border-radius:3px}}
    .pin3d{{position:absolute;transform:translate(-50%,-50%);width:18px;height:18px;border-radius:50%;color:#FFF;font-size:9.5px;font-weight:600;display:flex;align-items:center;justify-content:center;border:1.4px solid #FFF}}
    .pin3d.bwd{{border-radius:3px}}
    svg{{width:100%;height:auto;display:block}}
    .rf-series.dim,.ov-row.dim{{opacity:.11}}
    .bar-leg{{display:flex;flex-wrap:wrap;align-items:center;gap:10px;font-size:9.8px;color:var(--sub);margin-bottom:7px}}
    .bar-leg span{{display:inline-flex;align-items:center;gap:4px}}
    .sw-old{{display:inline-block;width:10px;height:7px;background:#C6C3BA;border-radius:2px}}
    .sw-new{{display:inline-block;width:10px;height:7px;background:#5A9FD4;border-radius:2px}}
    .sw-un{{display:inline-block;width:2px;height:10px;border-left:2px dashed var(--p600)}}
    .sw-sota{{display:inline-block;width:2px;height:10px;background:#D85A30}}
    .mgrid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6.5px}}
    @media(max-width:640px){{.mgrid{{grid-template-columns:1fr}}}}
    .mcard{{background:var(--bg);border:1px solid var(--line2);border-radius:7px;padding:6.5px 8px;display:flex;flex-direction:column;gap:5px;min-width:0}}
    .mc-top{{display:flex;justify-content:space-between;align-items:center;gap:4px}}
    .mc-nm{{font-size:10.4px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
    .mc-r{{display:inline-flex;align-items:center;gap:3px;flex-shrink:0}}
    .mc-sp{{font-size:10.5px;font-weight:500;color:var(--b600)}}
    .cbar-row{{display:grid;grid-template-columns:1fr 84px;align-items:center;gap:7px}}
    .ctrack{{position:relative;height:9px;border-radius:99px;background:#EFECE5;border:1px solid #C8C5BC;overflow:visible}}
    .c-new{{position:absolute;left:0;top:0;height:100%;border-radius:99px;background:rgba(90,159,212,.85)}}
    .c-old{{position:absolute;left:0;top:0;height:100%;border-radius:99px 0 0 99px;background:#C6C3BA;border-right:1.5px solid #5F5E5A}}
    .c-unfused{{position:absolute;top:-3px;bottom:-3px;width:0;border-left:1.8px dashed var(--p600);z-index:4}}
    .c-sota{{position:absolute;top:-4px;bottom:-2px;width:1.8px;background:#D85A30;z-index:5}}
    .c-sota::before{{content:"";position:absolute;top:-4px;left:-3px;border-left:4px solid transparent;border-right:4px solid transparent;border-top:5px solid #D85A30}}
    .cval{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:9.6px;color:var(--g800);text-align:right;white-space:nowrap}}
    table{{width:100%;border-collapse:collapse;font-size:10.6px}}
    th,td{{padding:5px 6px;border-bottom:1px solid #ECEAE4;text-align:left;vertical-align:top}}
    th{{background:var(--g50);font-weight:500;color:var(--sub);white-space:nowrap}}
    .mono{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:9.8px}}
    .r-sub{{font-size:9.5px;color:var(--sub);margin-top:2px;line-height:1.3}}
    .muted{{color:var(--sub);font-size:10.5px}}
    .dir-tag{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:9.2px;background:var(--g50);color:var(--g800);padding:0.5px 4.5px;border-radius:4px;border:1px solid var(--line2)}}
    .mchip{{display:inline-block;font-size:9px;padding:0.5px 4.5px;border-radius:4px;background:var(--p50);color:var(--p800);border:1px solid var(--p200);margin:1px 2px 1px 0}}
    .b{{font-size:9.2px;font-weight:500;padding:0.5px 6px;border-radius:99px;border:1px solid;white-space:nowrap;display:inline-block}}
    .b-done{{background:var(--b50);color:var(--b800);border-color:var(--b200)}}
    .b-open{{background:var(--p50);color:var(--p800);border-color:var(--p200)}}
    .b-warn{{background:var(--a50);color:var(--a800);border-color:var(--a200)}}
    .b-err{{background:var(--c50);color:var(--c800);border-color:var(--c200)}}
    .b-wait{{background:var(--g50);color:var(--g800);border-color:var(--g200)}}
    .b-fuse{{background:var(--r50);color:var(--r800);border-color:var(--r200)}}
  </style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>{_esc(project_name)} · Multi-Window SOL Live Board</h1>
    <div class="hdr-meta">
      <span class="b {'b-done' if (total_items > 0 and total_cleared == total_items) else 'b-open'}">Cleared {total_cleared}/{total_items} ({overall_pct}%)</span>
      <span class="b b-wait">Windows {sum(len(g['windows']) for g in per_gpu.values())} · S3 Passed {s3_passed_wins}/{sum(len(g['windows']) for g in per_gpu.values())}</span>
      {f'<span class="b b-fuse">Planned Queue +{planned_pending}</span>' if planned_pending else ''}
      <span>Updated {now}</span>
    </div>
  </div>
  <div class="kpi-strip">{''.join(kpi_html)}</div>
  <div class="tabs">
    <div class="tbtns">
      <button type="button" class="tbtn active" data-sub="matrix">1. Candidate Progress</button>
      <button type="button" class="tbtn" data-sub="roof2d">2. 2D Roofline + Cards</button>
      <button type="button" class="tbtn" data-sub="roof3d">3. 3D WebGL Roofline &amp; Coupling</button>
    </div>
    <div class="gtabs">{''.join(gbtn_html)}</div>
  </div>
  {''.join(panes_html)}
</div>
<script>
(function(){{
  const GL3_DATA = {gl3_json};
  let curGpu = {json.dumps(gpu_keys[0])}, curSub = 'matrix';
  const glState = {{}};

  function _vSub(a,b){{return [a[0]-b[0],a[1]-b[1],a[2]-b[2]];}}
  function _vCross(a,b){{return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}}
  function _vDot(a,b){{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}}
  function _vNorm(a){{const l=Math.hypot(a[0],a[1],a[2])||1;return [a[0]/l,a[1]/l,a[2]/l];}}
  function _mMul(a,b){{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o;}}
  function _mPersp(fovy,asp,zn,zf){{const f=1/Math.tan(fovy/2),o=new Float32Array(16);o[0]=f/asp;o[5]=f;o[10]=(zf+zn)/(zn-zf);o[11]=-1;o[14]=(2*zf*zn)/(zn-zf);return o;}}
  function _mLookAt(eye,ctr,up){{const f=_vNorm(_vSub(ctr,eye)),s=_vNorm(_vCross(f,up)),u=_vCross(s,f);return new Float32Array([s[0],u[0],-f[0],0,s[1],u[1],-f[1],0,s[2],u[2],-f[2],0,-_vDot(s,eye),-_vDot(u,eye),_vDot(f,eye),1]);}}
  function _proj(mvp,p,w,h){{const x=p[0],y=p[1],z=p[2],cx=mvp[0]*x+mvp[4]*y+mvp[8]*z+mvp[12],cy=mvp[1]*x+mvp[5]*y+mvp[9]*z+mvp[13],cz=mvp[2]*x+mvp[6]*y+mvp[10]*z+mvp[14],cw=mvp[3]*x+mvp[7]*y+mvp[11]*z+mvp[15];if(cw<=0.001)return null;return [(cx/cw*0.5+0.5)*w,(1-(cy/cw*0.5+0.5))*h,cz/cw];}}
  function _toW(pt){{return [(pt[0]-0.5)*2.0, pt[2]*1.35, (pt[1]-0.5)*2.0];}}
  function _mkM(){{return {{pos:[],norm:[]}};}}
  function _tri(m,a,b,c){{const n=_vNorm(_vCross(_vSub(b,a),_vSub(c,a)));[a,b,c].forEach(p=>{{m.pos.push(p[0],p[1],p[2]);m.norm.push(n[0],n[1],n[2]);}});}}
  function _quad(m,a,b,c,d){{_tri(m,a,b,c);_tri(m,a,c,d);}}
  function _sph(ctr,r,lat,lon){{const m=_mkM();const pt=(i,j)=>{{const th=i/lat*Math.PI,ph=j/lon*Math.PI*2,nx=Math.sin(th)*Math.cos(ph),ny=Math.cos(th),nz=Math.sin(th)*Math.sin(ph);return [[ctr[0]+nx*r,ctr[1]+ny*r,ctr[2]+nz*r],[nx,ny,nz]];}};for(let i=0;i<lat;i++)for(let j=0;j<lon;j++){{const a=pt(i,j),b=pt(i+1,j),c=pt(i+1,j+1),d=pt(i,j+1);[a,b,c,a,c,d].forEach(v=>{{m.pos.push(v[0][0],v[0][1],v[0][2]);m.norm.push(v[1][0],v[1][1],v[1][2]);}});}}return m;}}
  function _cyl(p0,p1,r0,r1,segs){{const m=_mkM(),dir=_vSub(p1,p0),len=Math.hypot(dir[0],dir[1],dir[2]);if(len<1e-4)return m;const ax=_vNorm(dir),ref=Math.abs(ax[1])<0.9?[0,1,0]:[1,0,0],u=_vNorm(_vCross(ax,ref)),v=_vCross(ax,u);for(let i=0;i<segs;i++){{const a0=i/segs*Math.PI*2,a1=(i+1)/segs*Math.PI*2,c0=Math.cos(a0),s0=Math.sin(a0),c1=Math.cos(a1),s1=Math.sin(a1);const b0=[p0[0]+(u[0]*c0+v[0]*s0)*r0,p0[1]+(u[1]*c0+v[1]*s0)*r0,p0[2]+(u[2]*c0+v[2]*s0)*r0],b1=[p0[0]+(u[0]*c1+v[0]*s1)*r0,p0[1]+(u[1]*c1+v[1]*s1)*r0,p0[2]+(u[2]*c1+v[2]*s1)*r0],t0=[p1[0]+(u[0]*c0+v[0]*s0)*r1,p1[1]+(u[1]*c0+v[1]*s0)*r1,p1[2]+(u[2]*c0+v[2]*s0)*r1],t1=[p1[0]+(u[0]*c1+v[0]*s1)*r1,p1[1]+(u[1]*c1+v[1]*s1)*r1,p1[2]+(u[2]*c1+v[2]*s1)*r1];_quad(m,b0,b1,t1,t0);}}return m;}}
  function _roofZ(x,y){{const zH=x<0.36?(x/0.36)*0.88:0.88, zC=y>0.58?0.88-((y-0.58)/0.42)*0.66:0.88; return Math.min(0.88,zH,zC);}}
  function _effZ(x,y,eff){{const r=_roofZ(x,y); return eff<=1.0?Math.max(0.06,eff*r):Math.min(0.95,r*(1+Math.min(0.14,(eff-1)*0.22)));}}

  function ensureGL(gpu){{
    if (glState[gpu]) return glState[gpu];
    const cvs = document.querySelector(`.gl3-canvas[data-gpu="${{gpu}}"]`);
    if (!cvs) return null;
    const gl = cvs.getContext('webgl', {{antialias:true,alpha:false,preserveDrawingBuffer:true}});
    if (!gl) {{ cvs.parentElement.style.display='none'; return null; }}
    const vs = "attribute vec3 aP;attribute vec3 aN;uniform mat4 uM;varying vec3 vN;void main(){{vN=aN;gl_Position=uM*vec4(aP,1.0);}}";
    const fs = "precision mediump float;varying vec3 vN;uniform vec4 uC;void main(){{vec3 N=normalize(vN);if(!gl_FrontFacing)N=-N;float d=max(dot(N,normalize(vec3(0.55,0.95,0.45))),0.0)*0.26+0.74;gl_FragColor=vec4(uC.rgb*d,uC.a);}}";
    const mkS=(t,s)=>{{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}};
    const prg = gl.createProgram();
    gl.attachShader(prg, mkS(gl.VERTEX_SHADER, vs)); gl.attachShader(prg, mkS(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prg); gl.useProgram(prg);
    const rH=_mkM(), rT=_mkM(), rC=_mkM();
    const A=_toW([0,0,0]),B=_toW([0,1,0]),J=_toW([0.09,1,0.22]),D=_toW([0.36,0,0.88]),E=_toW([1,0,0.88]),F=_toW([1,0.58,0.88]),G=_toW([0.36,0.58,0.88]),H=_toW([1,1,0.22]);
    _tri(rH,A,B,J); _tri(rH,A,J,G); _tri(rH,A,G,D); _quad(rT,D,G,F,E); _quad(rC,G,J,H,F);
    const grid=[]; for(let i=0;i<=4;i++){{const t=-1+i*0.5;grid.push([-1,0.004,t],[1,0.004,t],[t,0.004,-1],[t,0.004,1]);}}
    const st = {{
      gl, cvs, prg,
      loc: {{p:gl.getAttribLocation(prg,'aP'), n:gl.getAttribLocation(prg,'aN'), m:gl.getUniformLocation(prg,'uM'), c:gl.getUniformLocation(prg,'uC')}},
      buf: {{p:gl.createBuffer(), n:gl.createBuffer()}},
      meshes: {{grid, rH, rT, rC, edges:[A,B,B,J,J,G,G,D,D,A,D,E,E,F,F,G,J,H,H,F,_toW([0,0,0]),_toW([0,0,0.96])]}},
      yaw:0.62, pitch:0.44, dist:4.5, tk:'all', fm:'all', drag:null
    }};
    cvs.addEventListener('pointerdown', e=>{{st.drag={{x:e.clientX,y:e.clientY,yaw:st.yaw,pitch:st.pitch}};cvs.setPointerCapture(e.pointerId);}});
    cvs.addEventListener('pointermove', e=>{{if(!st.drag)return;st.yaw=st.drag.yaw-(e.clientX-st.drag.x)*0.008;st.pitch=Math.max(0.08,Math.min(1.25,st.drag.pitch+(e.clientY-st.drag.y)*0.007));drawGL(gpu);}});
    cvs.addEventListener('pointerup', ()=>{{st.drag=null;}});
    cvs.addEventListener('wheel', e=>{{e.preventDefault();st.dist=Math.max(2.8,Math.min(6.4,st.dist+e.deltaY*0.003));drawGL(gpu);}}, {{passive:false}});
    glState[gpu] = st;
    return st;
  }}

  function drawGL(gpu){{
    const st = ensureGL(gpu); if (!st) return;
    const {{gl, cvs, loc, buf, meshes}} = st;
    const w = cvs.clientWidth || 720, h = cvs.clientHeight || 280, dpr = window.devicePixelRatio || 1;
    if (cvs.width !== Math.round(w*dpr) || cvs.height !== Math.round(h*dpr)){{ cvs.width=Math.round(w*dpr); cvs.height=Math.round(h*dpr); }}
    gl.viewport(0,0,cvs.width,cvs.height);
    const eye = [Math.sin(st.yaw)*Math.cos(st.pitch)*st.dist, 0.55+Math.sin(st.pitch)*st.dist, Math.cos(st.yaw)*Math.cos(st.pitch)*st.dist];
    const vp = _mMul(_mPersp(0.58, w/h, 0.1, 30), _mLookAt(eye, [0, 0.44, 0], [0, 1, 0]));
    gl.clearColor(0.980, 0.976, 0.961, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniformMatrix4fv(loc.m, false, vp);
    const drawM = (m, col, mode) => {{
      if(!m.pos.length) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.p); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(m.pos), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(loc.p); gl.vertexAttribPointer(loc.p, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.n); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(m.norm), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(loc.n); gl.vertexAttribPointer(loc.n, 3, gl.FLOAT, false, 0, 0);
      gl.uniform4f(loc.c, col[0], col[1], col[2], col[3]);
      gl.drawArrays(mode || gl.TRIANGLES, 0, m.pos.length/3);
    }};
    const drawL = (pts, col) => {{ const m={{pos:[],norm:[]}}; pts.forEach(p=>{{m.pos.push(p[0],p[1],p[2]);m.norm.push(0,1,0);}}); drawM(m, col, gl.LINES); }};
    const drawRing = (ctr, r, col) => {{ const pts=[]; for(let i=0;i<24;i++){{const a0=i/24*Math.PI*2,a1=(i+1)/24*Math.PI*2;pts.push([ctr[0]+Math.cos(a0)*r,ctr[1],ctr[2]+Math.sin(a0)*r],[ctr[0]+Math.cos(a1)*r,ctr[1],ctr[2]+Math.sin(a1)*r]);}} drawL(pts,col); }};

    drawL(meshes.grid, [0.80,0.79,0.75,1.0]);
    const hud = document.querySelector(`.gl3-hud[data-gpu="${{gpu}}"]`);
    if (hud) hud.innerHTML = '';
    const items = (GL3_DATA[gpu] || []).filter(c => (st.tk==='all'||c.track===st.tk) && (st.fm==='all'||c.form===st.fm));
    items.forEach((c, idx) => {{
      const z0 = _effZ(c.px, c.py, c.pzOld), z1 = _effZ(c.px, c.py, c.pz);
      const w0 = _toW([c.px, c.py, z0]), w1 = _toW([c.px, c.py, z1]);
      const col = c.bound==='comm' ? [0.72,0.23,0.40] : [0.09,0.37,0.65];
      const hex = c.bound==='comm' ? '#993556' : '#185FA5';
      drawL([[w1[0],0.01,w1[2]], w1], [col[0],col[1],col[2],0.45]);
      drawM(_sph(w0, 0.036, 10, 14), [0.71,0.70,0.66,1.0]);
      if (Math.hypot(w1[0]-w0[0],w1[1]-w0[1],w1[2]-w0[2]) > 0.05) drawM(_cyl(w0, w1, 0.016, 0.016, 12), [col[0],col[1],col[2],1.0]);
      drawM(_sph(w1, 0.048, 14, 18), [col[0],col[1],col[2],1.0]);
      if (c.unfusedPct !== null && c.unfusedPct !== undefined) {{
        const wU = _toW([c.px, c.py, _effZ(c.px, c.py, c.unfusedPct/100)]);
        drawRing(wU, 0.092, [0.33,0.29,0.72,0.95]);
      }}
      if (c.sotaPct !== null && c.sotaPct !== undefined) {{
        const wS = _toW([c.px+0.08, c.py, _effZ(c.px, c.py, c.sotaPct/100)]);
        drawL([w1, wS], [0.85,0.35,0.19,0.7]);
        drawM(_sph(wS, 0.034, 10, 14), [0.85,0.35,0.19,1.0]);
      }}
      if (hud) {{
        const sp = _proj(vp, [w1[0], w1[1]+0.10, w1[2]], w, h);
        if (sp) {{
          const d = document.createElement('div');
          d.className = 'pin3d' + (c.track==='bwd'?' bwd':'');
          d.style.left = sp[0].toFixed(1)+'px'; d.style.top = sp[1].toFixed(1)+'px'; d.style.background = hex;
          d.textContent = String(idx+1); hud.appendChild(d);
        }}
      }}
    }});
    gl.depthMask(false);
    drawM(meshes.rH, [0.22,0.54,0.87,0.15]); drawM(meshes.rT, [0.09,0.37,0.65,0.13]); drawM(meshes.rC, [0.83,0.33,0.49,0.18]);
    drawL(meshes.edges, [0.36,0.35,0.42,0.58]);
    gl.depthMask(true);
    if (hud) {{
      [{{p:_toW([0.52,1.10,0]),t:'AI ->',c:'#0C447C'}},{{p:_toW([1.12,0.56,0]),t:'Comm ->',c:'#72243E'}},{{p:_toW([0,0,1.02]),t:'Eff ^',c:'#2C2C2A'}}].forEach(ax=>{{
        const q = _proj(vp, ax.p, w, h); if(!q) return;
        const dv = document.createElement('div'); dv.className='ax3d';
        dv.style.left=q[0].toFixed(1)+'px'; dv.style.top=q[1].toFixed(1)+'px'; dv.style.color=ax.c; dv.textContent=ax.t; hud.appendChild(dv);
      }});
    }}
  }}

  function syncView(){{
    document.querySelectorAll('.kpi,.gbtn').forEach(el => el.classList.toggle('active', el.dataset.gpu === curGpu));
    document.querySelectorAll('.tbtn').forEach(el => el.classList.toggle('active', el.dataset.sub === curSub));
    document.querySelectorAll('.arch-pane').forEach(p => {{
      const isCur = p.dataset.arch === curGpu;
      p.classList.toggle('show', isCur);
      if (isCur) p.querySelectorAll('.subp').forEach(sp => sp.classList.toggle('show', sp.dataset.sub === curSub));
    }});
    if (curSub === 'roof3d') requestAnimationFrame(() => drawGL(curGpu));
  }}
  document.querySelectorAll('.kpi,.gbtn').forEach(el => el.onclick = () => {{ curGpu = el.dataset.gpu; syncView(); }});
  document.querySelectorAll('.tbtn').forEach(el => el.onclick = () => {{ curSub = el.dataset.sub; syncView(); }});
  document.querySelectorAll('.rchips .fchip').forEach(c => c.onclick = () => {{
    const rf = c.dataset.rf, box = c.closest('.card');
    box.querySelectorAll('.rchips .fchip').forEach(x => x.classList.toggle('active', x.dataset.rf === rf));
    box.querySelectorAll('tbody tr[data-dim]').forEach(tr => {{
      let ok = true;
      if (rf === 'P0') ok = tr.dataset.prio === 'P0';
      else if (rf === '2D' || rf === '3D') ok = tr.dataset.dim === rf;
      else if (rf === 'fuse') ok = tr.dataset.fuse === '1';
      else if (rf === 'open') ok = tr.dataset.cleared === '0';
      else if (rf === 'cleared') ok = tr.dataset.cleared === '1';
      tr.style.display = ok ? '' : 'none';
    }});
  }});
  document.querySelectorAll('.fbar').forEach(bar => {{
    let tk = 'all', fm = 'all';
    const subp = bar.closest('.subp');
    const arch = bar.closest('.arch-pane').dataset.arch;
    function applyDual(){{
      subp.querySelectorAll('.rf-series,.ov-row').forEach(g => {{
        const ok = (tk==='all'||g.dataset.track===tk) && (fm==='all'||g.dataset.form===fm);
        g.classList.toggle('dim', !ok);
      }});
      subp.querySelectorAll('.mcard').forEach(c => {{
        const ok = (tk==='all'||c.dataset.track===tk) && (fm==='all'||c.dataset.form===fm);
        c.style.display = ok ? '' : 'none';
      }});
      if (bar.dataset.scope === 'r3d' && glState[arch]) {{
        glState[arch].tk = tk; glState[arch].fm = fm; drawGL(arch);
      }}
    }}
    bar.querySelectorAll('[data-tk]').forEach(b => b.onclick = () => {{ tk=b.dataset.tk; bar.querySelectorAll('[data-tk]').forEach(x=>x.classList.toggle('active',x.dataset.tk===tk)); applyDual(); }});
    bar.querySelectorAll('[data-fm]').forEach(b => b.onclick = () => {{ fm=b.dataset.fm; bar.querySelectorAll('[data-fm]').forEach(x=>x.classList.toggle('active',x.dataset.fm===fm)); applyDual(); }});
  }});
  document.querySelectorAll('.rot-btn').forEach(b => b.onclick = () => {{
    const arch = b.closest('.arch-pane').dataset.arch, st = ensureGL(arch); if (!st) return;
    b.parentElement.querySelectorAll('.rot-btn').forEach(x => x.classList.toggle('active', x === b));
    if (b.dataset.preset === 'iso')  {{ st.yaw=0.62; st.pitch=0.44; st.dist=4.5; }}
    if (b.dataset.preset === 'comm') {{ st.yaw=0.08; st.pitch=0.16; st.dist=4.5; }}
    if (b.dataset.preset === 'hbm')  {{ st.yaw=1.48; st.pitch=0.16; st.dist=4.5; }}
    drawGL(arch);
  }});
}})();
</script>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    import os
    import tempfile

    lock_p = out_path.parent / f".{out_path.name}.lock"
    with lock_p.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as tfh:
                tfh.write(html)
                tfh.flush()
                os.fsync(tfh.fileno())
            os.replace(tmp_name, out_path)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    png_info: dict[str, Any] = {"rendered": False, "png": None}
    if render_png:
        png_path = out_path.with_suffix(".png")
        png_info = render_png_from_html(out_path, png_path, width=960, height=860)
    return {
        "out": str(out_path),
        "windows": sum(len(g["windows"]) for g in per_gpu.values()),
        "cleared": total_cleared,
        "total": total_items,
        "planned_pending": planned_pending,
        "png": png_info.get("png"),
    }

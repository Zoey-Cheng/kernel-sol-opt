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
    label_elems = []
    has_unfused_marker = False
    for it, col, coords in series_data:
        if len(coords) >= 2:
            pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
            series_elems.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2" stroke-linecap="round"/>')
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
                d = 4.6
                pts = f"{lx:.1f},{uy-d:.1f} {lx+d:.1f},{uy:.1f} {lx:.1f},{uy+d:.1f} {lx-d:.1f},{uy:.1f}"
                series_elems.append(
                    f'<polygon points="{pts}" fill="#FAF9F5" stroke="{col}" stroke-width="1.4" stroke-opacity="0.78"/>'
                )
                has_unfused_marker = True
        for j, (x, y, lbl) in enumerate(coords):
            r = 4.8 if j == len(coords) - 1 else 3.0
            fill = col if j == len(coords) - 1 else "#FAF9F5"
            series_elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{col}" stroke-width="1.6"/>')
            if j == len(coords) - 1:
                sol_s = f"{it.get('sol_practical_pct', 0.0):.0f}%"
                lbl_str = f"{_trunc(it['name'], 34)} ({sol_s})"
                tx, ty, anchor, (bx0, by0, bx1, by1) = _place_label(x, y, lbl_str)
                anchor_attr = ' text-anchor="end"' if anchor == "end" else ""
                leader = ""
                if abs(ty - y) > 18.0:
                    lx = bx0 if anchor == "start" else bx1
                    ly = (by0 + by1) / 2.0
                    leader = f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" stroke="{col}" stroke-width="0.9" stroke-opacity="0.45" stroke-dasharray="2 2"/>'
                label_elems.append(
                    f'{leader}'
                    f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1 - bx0:.1f}" height="{by1 - by0:.1f}" rx="3" fill="#FAF9F5" fill-opacity="0.92" stroke="#E7E5DF" stroke-width="0.6"/>'
                    f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="10.2" font-weight="500" fill="{col}"{anchor_attr}>{_esc(lbl_str)}</text>'
                )
    series_elems.extend(label_elems)

    u_note = " · Diamond=Pre-hoc Unfused SOL" if has_unfused_marker else ""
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
        serial_line = ""
        if r_serial is not None:
            w_ser = bw * min(1.0, r_serial / max_r)
            serial_line = f'<line x1="{x0+w_ser:.1f}" y1="{y+2}" x2="{x0+w_ser:.1f}" y2="{y+40}" stroke="#5F5E5A" stroke-width="1.3" stroke-dasharray="3 3"/>'
            has_serial = True
        bars.append(
            f'<text x="16" y="{y+18}" font-size="11" font-weight="500" fill="#1F1E1D">{short_name}</text>'
            f'<text x="16" y="{y+34}" font-size="10" fill="#5F5E5A">{_esc(it["status"])} · {it.get("speedup", 1.0):.2f}x</text>'
            f'<rect x="{x0}" y="{y+6}" width="{w_base:.1f}" height="10" rx="3" fill="#D3D1C7"/>'
            f'<rect x="{x0}" y="{y+20}" width="{w_cur:.1f}" height="14" rx="3" fill="{col}" fill-opacity="0.82"/>'
            f'{serial_line}'
            f'<line x1="{x0+w_ideal:.1f}" y1="{y+2}" x2="{x0+w_ideal:.1f}" y2="{y+40}" stroke="#993C1D" stroke-width="1.5" stroke-dasharray="4 3"/>'
            f'<text x="{x0+bw+12}" y="{y+28}" font-size="11" fill="#1F1E1D">cur {r_cur:.2f}x (R0 {r_base:.2f}x)</text>'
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
        if u_pct is not None:
            gap_s = f", gap {float(fgap):.0f}%" if fgap is not None else ""
            metric = f"{metric} · unfused {float(u_pct):.0f}%{gap_s}"
        fa_st = it.get("fusion_audit_status")
        fa_badge = ""
        if fa_st == "verified":
            fa_badge = ' <span class="b b-done">fusion_audit</span>'
        elif fa_st in ("failed", "missing_unfused_accounting"):
            fa_badge = ' <span class="b b-warn">fusion_audit</span>'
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


def render_live_board(live_dir: Path, out_path: Path, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate multi-window summaries from kso.yaml or auto-discovered live_dir subdirectories [F6]."""
    windows: list[tuple[str, str]] = []
    if cfg and cfg.get("windows"):
        windows = [(str(w["tag"]), str(w.get("title") or w["tag"])) for w in cfg["windows"]]
    elif live_dir.is_dir():
        for sub in sorted(live_dir.iterdir()):
            if sub.is_dir() and list(sub.glob("*_latest_summary.json")):
                windows.append((sub.name, f"Window · {sub.name}"))

    total_cleared = 0
    total_items = 0
    cards = []
    for tag, title in windows:
        d = live_dir / tag
        sums = []
        if d.is_dir():
            for fp in sorted(d.glob("*_latest_summary.json")):
                try:
                    sums.append(json.loads(fp.read_text(encoding="utf-8")))
                except Exception:
                    continue
        if not sums:
            cards.append(f'<div class="card"><div class="ch"><h2>{title}</h2><span class="b b-wait">Waiting R1</span></div></div>')
            continue
        wc, wt = 0, 0
        blocks = []
        for s in sums:
            rows = []
            for it in s.get("items", []):
                wt += 1
                st = str(it.get("status", "OPEN"))
                if st in CLEARED_STATUSES:
                    wc += 1
                traj = it.get("trajectory", [])
                if it.get("category") == "comm_3d":
                    ts = " -> ".join(f"{p['label']}:{p['ratio']:.2f}x" for p in traj if p.get("ratio") is not None) or "pending"
                else:
                    ts = " -> ".join(f"{p['label']}:{p['sol_practical_pct']:.0f}%" for p in traj if p.get("sol_practical_pct") is not None) or "pending"
                rows.append(
                    f'<tr><td>{it["name"]}</td><td class="mono">{ts}</td><td>{float(it.get("speedup", 1.0)):.2f}x</td>'
                    f'<td><span class="b {_status_badge_class(st)}">{st}</span></td></tr>'
                )
            blocks.append(
                f'<div class="sub"><div class="sh"><b>{str(s.get("gpu", "")).upper()}</b> · R{s.get("round")} · {s.get("verdict")}</div>'
                f'<table><thead><tr><th>Target</th><th>Trajectory</th><th>Speedup</th><th>Status</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            )
        total_cleared += wc
        total_items += wt
        bc = "b-done" if (wt > 0 and wc == wt) else "b-open"
        cards.append(f'<div class="card"><div class="ch"><h2>{title}</h2><span class="b {bc}">Cleared {wc}/{wt}</span></div>{"".join(blocks)}</div>')

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kernel SOL Live Board</title>
<style>
  body{{margin:0;padding:12px;background:#FAF9F5;color:#1F1E1D;font-family:-apple-system,BlinkMacSystemFont,sans-serif;}}
  .wrap{{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:10px;}}
  .hd{{display:flex;justify-content:space-between;align-items:center;}}
  .hd h1{{margin:0;font-size:16px;font-weight:500;}}
  .grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px;}}
  @media(max-width:760px){{.grid{{grid-template-columns:1fr;}}}}
  .card{{background:#FFF;border:1px solid #D3D1C7;border-radius:9px;padding:10px 12px;}}
  .ch{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;}}
  .ch h2{{margin:0;font-size:13px;font-weight:500;}}
  .sh{{font-size:11.5px;margin:6px 0 4px;}}
  table{{width:100%;border-collapse:collapse;font-size:11px;}}
  th,td{{padding:4px 6px;border-bottom:1px solid #ECEAE4;text-align:left;}}
  th{{background:#F1EFE8;font-weight:500;}}
  .mono{{font-family:ui-monospace,Menlo,monospace;font-size:10px;}}
  .b{{font-size:10px;font-weight:500;padding:1px 7px;border-radius:99px;border:1px solid;white-space:nowrap;}}
  .b-done{{background:#E6F1FB;color:#0C447C;border-color:#85B7EB;}}
  .b-open{{background:#EEEDFE;color:#3C3489;border-color:#AFA9EC;}}
  .b-warn{{background:#FAEEDA;color:#633806;border-color:#EF9F27;}}
  .b-err{{background:#FAECE7;color:#712B13;border-color:#F0997B;}}
  .b-wait{{background:#F1EFE8;color:#444441;border-color:#B4B2A9;}}
</style></head><body><div class="wrap">
  <div class="hd"><h1>Kernel SOL Live Board · Cleared {total_cleared}/{total_items}</h1><span>Updated {now}</span></div>
  <div class="grid">{''.join(cards) if cards else '<div class="card">No window snapshots found yet.</div>'}</div>
</div></body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return {"out": str(out_path), "windows": len(windows), "cleared": total_cleared, "total": total_items}

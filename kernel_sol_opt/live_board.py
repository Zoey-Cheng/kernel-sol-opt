#!/usr/bin/env python3
"""汇总多窗实时轮次目录（live_rounds/），生成四窗实时寻优趋势汇总 HTML 看板。

严禁合成数据：仅读取由 roofline-judge 落盘的真实轮次摘要 JSON；
无真实轮次时直接返回 LIVE_ROUNDS_COUNT=0。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any


DEFAULT_WINDOWS = [
    ("bw_2d", "Window 1 · Blackwell 2D (B200 + GB300)"),
    ("hp_2d", "Window 2 · Hopper 2D (H20 + H100)"),
    ("bw_3d", "Window 3 · Blackwell 3D Multi-GPU Comm"),
    ("hp_3d", "Window 4 · Hopper 3D Multi-GPU Comm"),
]


def collect_summaries(live_dir: Path, windows: list[tuple[str, str]]) -> dict[str, list[dict[str, Any]]]:
    res: dict[str, list[dict[str, Any]]] = {}
    for tag, _ in windows:
        d = live_dir / tag
        items: list[dict[str, Any]] = []
        if d.exists():
            for fp in sorted(d.glob("*_latest_summary.json")):
                try:
                    items.append(json.loads(fp.read_text(encoding="utf-8")))
                except Exception:
                    continue
        res[tag] = items
    return res


def render_board(grouped: dict[str, list[dict[str, Any]]], windows: list[tuple[str, str]]) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    cards = []
    for tag, title in windows:
        sums = grouped.get(tag, [])
        if not sums:
            cards.append(
                f'<div class="card"><div class="ch"><h2>{title}</h2><span class="b b-wait">Waiting Round 1</span></div>'
                f'<p class="muted">No roofline-judge snapshot yet.</p></div>'
            )
            continue
        blocks = []
        for s in sums:
            v = s.get("verdict", "CONTINUE_NEXT_ROUND")
            bc = "b-stop" if v == "ALLOW_STOP" else "b-open"
            rows = []
            for it in s.get("items", []):
                traj = it.get("trajectory", [])
                if it.get("category") == "comm_3d":
                    ts = " → ".join(f"{p['label']}:{p['ratio']:.2f}x" for p in traj if p.get("ratio") is not None) or "pending"
                else:
                    ts = " → ".join(f"{p['label']}:{p['sol']:.0f}%" for p in traj)
                st = it.get("status", "OPEN")
                sc = "b-stop" if st.startswith("STOP") else ("b-reg" if st == "REGRESSION" else ("b-probe" if st in ("VERIFY_SOTA", "PROBE_SOTA") else "b-open"))
                rows.append(f'<tr><td>{it["name"]}</td><td class="mono">{ts}</td><td>{it.get("speedup",1.0):.2f}×</td><td><span class="b {sc}">{st}</span></td></tr>')
            blocks.append(
                f'<div class="sub"><div class="sh"><b>{str(s.get("gpu","")).upper()}</b> · Round {s.get("round")} · <span class="b {bc}">{v}</span></div>'
                f'<table><thead><tr><th>Kernel</th><th>Round Trend</th><th>Speedup</th><th>Status</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            )
        cards.append(f'<div class="card"><div class="ch"><h2>{title}</h2></div>{"".join(blocks)}</div>')

    return f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="use-iframe" content="true"><meta name="html-box-height-mode" content="auto">
<title>Kernel SOL Live Optimization Trend Board</title>
<style>
  body {{ margin:0; padding:12px; background:#FAF9F5; color:#1F1E1D; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif; }}
  .wrap {{ max-width:960px; margin:0 auto; display:flex; flex-direction:column; gap:10px; }}
  .hd {{ display:flex; justify-content:space-between; align-items:center; }}
  .hd h1 {{ margin:0; font-size:16px; font-weight:600; }}
  .hd span {{ font-size:11.5px; color:#5F5E5A; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
  @media (max-width:760px) {{ .grid {{ grid-template-columns:1fr; }} }}
  .card {{ background:#FFFFFF; border:1px solid #D3D1C7; border-radius:9px; padding:10px 12px; }}
  .ch {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }}
  .ch h2 {{ margin:0; font-size:13.5px; font-weight:600; }}
  .sh {{ font-size:12px; margin:6px 0 4px; color:#2C2C2A; }}
  .muted {{ margin:4px 0 0; font-size:11.5px; color:#7A776F; }}
  table {{ width:100%; border-collapse:collapse; font-size:11px; }}
  th, td {{ padding:4px 6px; border-bottom:1px solid #ECEAE4; text-align:left; }}
  th {{ background:#F1EFE8; font-weight:500; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.2px; }}
  .b {{ font-size:10px; font-weight:600; padding:1px 7px; border-radius:99px; border:1px solid; white-space:nowrap; }}
  .b-stop  {{ background:#E6F1FB; color:#0C447C; border-color:#85B7EB; }}
  .b-probe {{ background:#FEF3C7; color:#92400E; border-color:#F59E0B; }}
  .b-open  {{ background:#EEEDFE; color:#3C3489; border-color:#AFA9EC; }}
  .b-reg   {{ background:#FAECE7; color:#712B13; border-color:#F0997B; }}
  .b-wait  {{ background:#F1EFE8; color:#5F5E5A; border-color:#D3D1C7; }}
</style></head>
<body><div class="wrap">
  <div class="hd"><h1>Kernel SOL Live Trend Board (R0 → Current)</h1><span>Updated {now}</span></div>
  <div class="grid">{''.join(cards)}</div>
</div></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate live_rounds snapshots into a multi-window trend HTML board.")
    ap.add_argument("--live-dir", type=Path, required=True, help="Directory containing <window_tag>/*_latest_summary.json")
    ap.add_argument("--out", type=Path, required=True, help="Output HTML path")
    ap.add_argument("--force", action="store_true", help="Write board even when 0 snapshots exist")
    args = ap.parse_args()

    grouped = collect_summaries(args.live_dir, DEFAULT_WINDOWS)
    total = sum(len(v) for v in grouped.values())
    print(f"LIVE_ROUNDS_COUNT={total}")
    if total == 0 and not args.force:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_board(grouped, DEFAULT_WINDOWS), encoding="utf-8")
    print(f"LIVE_BOARD_HTML={args.out}")


if __name__ == "__main__":
    main()

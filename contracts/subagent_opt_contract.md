# Sub-Agent 算子寻优统一执行契约（三段式停手闭环 + 2D/3D 多卡）

> 所有负责优化 GPU 算子的子 Agent 在动代码前必须先读本契约，严守 0-ULP 红线与三段式停手闭环。

## 1. 最高红线：前向 0-ULP 一致 & 严禁合成样本

- **前向与通信（`forward_0ulp`）**：无论提速多少，破坏训推逐比特一致（`0-ULP`）一律作废。
  - **禁区**：禁改 K 维归约切块、固定分段长度、固定归约树顺序（禁无序 `atomicAdd`、禁动态 Split-K、禁前向用 `multimem.ld_reduce` 替代固定树）；禁单边改中间舍入点；禁按 `M` 切换不等价累加路径。
  - **自由空间**：输出维 `M/N` 分块、常驻核、L2 Swizzle、TMA 预取、多级双缓冲、Warp 角色分工、去 bank 冲突、PDL 重叠、保序融合、异步通信重叠。
- **训练反向（`backward_tol`）**：免 0-ULP，须过梯度数值容差（`cos ≥ 0.9999`、`allclose`、0 NaN），对标开源 SOTA 零税（`≤ 1.00×`）。
- **严禁合成样本**：所有评测与验收均使用真实负载与真实分布（如 Zipf 空专家、异构 varlen），读不到真实数据直接报错定位。

## 2. 每轮 6 步多 Agent 对抗闭环

1. **客观事实包**：更新纯客观 `opt_dossier.md`（≤200 行，禁主观归因），按 `sol-calc` 核对四类算子与分卡停手线。
2. **剖析定因**：冷 L2 ABBA 计时 + `ncu` / `torch.profiler` / 3D timeline，提炼 ≤5 行头号瓶颈。
3. **隔离对抗**：Proposer 提出 2–3 条异构路线 → 独立 Judge（绝不共用上下文）核查源码与 0-ULP 红线裁决 `ACCEPT / REJECT`。
4. **并行赛马**：并行实现放行路线，同卡冷 L2 ABBA 选出 Top-1；胜出项立即打干净 commit，败者记死因入 `learnings.md`。
5. **画图自判**：运行 `roofline-judge --input round_N.json --targets targets.json --out-dir <dir> --render-png`，亲眼 `read_file` 查看 2D/3D 实时趋势 PNG。
6. **三段式停手闭环（硬编码在 `roofline-judge`）**：
   - **Step 1（到线 → `VERIFY_SOTA`，退出码 2）**：针对**当前卡型**联网搜索全网最新开源 SOTA 并同卡同 shape 实测对拍；若原停手线偏低则当场调高继续挖；若确认无误则写 `sota_web_verified: true` 与 `oss_sota_source`。
   - **Step 2（确认无误 → `PROBE_SOTA`，退出码 2）**：强制再多试 1 轮试探超越 SOTA；若挖出 `≥1.5%` 净增益则趁势继续挖下去。
   - **Step 3（多试 1 轮挖不出更好 `<1.5%` → `STOP_SOTA`，退出码 0）**：全部达标且零回退，输出 `VERDICT=ALLOW_STOP` 方可收工释卡。

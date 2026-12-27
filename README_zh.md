# kernel-sol-opt

[English](README.md) | **简体中文**

> **面向高性能 GPU 算子（Blackwell B200/GB300 & Hopper H100/H20）的 2D+3D 物理光速（SOL）Roofline 调优底座、实时可视化看板与防早停验证框架。**

`kernel-sol-opt` 是一个独立、零侵入的开源外挂工具与 Agent Skills 套件。只需在任意 GPU 算子仓库中挂载一份配置文件（`kso.yaml`），即可通过统一命令行 `kso` 驱动从摸底、迭代剖析、看板追踪到端到端验收释卡的全流程。

## 一页看懂核心方法论

1. **四类算子与双精度轨道**：
   - **2D 单卡算子**：`single_2d`（纯计算/访存单核）、`multi_serial`（单卡多核串行融合）、`onchip_coupled`（寄存器/片上显存耦合核）。
   - **3D 多卡算子**：`comm_3d`（纯通信如 TP AllReduce / SHARP，以及边算边发的算通混合重叠如 EP All-to-All + MoE）。
   - **精度分轨**：`forward_0ulp`（前向与训推共用算子）死守逐比特一致（`diff_bits == 0`，最多允许比开源 SOTA 慢 5%）；`backward_tol`（反向/纯训练算子）走数值容差（`allclose` + 余弦相似度），速度须追平或反超开源 SOTA（`≤ 1.00×`）。
2. **双屋顶口径（理论峰防算错，实卡上限作达标线）**：
   - **芯片/链路理论峰值**（`gpu_specs.yaml`）只用于顶部异常拦截 **`FLOOR_INVALIDATED`（`EXIT=4`）**：2D 超过理论峰值 `100.5%`（不含启动延迟 `t_floor`），或 3D 打破理论/实测底线（`< 0.995×`），强制升版重锚，绝不误判达标。
   - **实卡可达到上限**（STREAM / cuBLASLt / DeepGEMM / 实测 NVLink & IB 带宽）作为 `100%` 达标屋顶，不做人为算法打折。
3. **开源 SOTA 只做最低门槛，不做停止线（1 拦截 + 3 出口）**：
   - 没过开源 SOTA 不放行；超过开源 SOTA 仍返回 `EXIT=2` 继续往物理极限挖，直到满足以下 3 个出口之一（且相对 R0 基线与相对上轮最优的双 95% 置信区间均无变慢 `min < 0.99`）：
     - **贴近极限（`DONE_SOL`）**：2D 达到实卡上限 `≥ 92%`（极小形状 `≤ 1.15× t_floor`），3D 压到理想重叠底线 `≤ 1.03×`（CE/SHARP）或 `≤ 1.05×`（纯 SM 通信），**且必须附本轮真机 `ncu/nsys` 产物 SHA-256**。
     - **确证榨干（`DONE_WALL`）**：历史账本与已校验 `dead_ends.jsonl`（严格按 `(算子, 显卡, floor_revision)` 过滤）证明至少尝试 `≥ 2` 种完全不同的思路，单轮 95% CI 上限提升均低于 `max(1.5%, e2e下限 / 占比)`，且附真机剖析 SHA-256 与独立 Judge 签字 JSON。
     - **达上限或外部受阻（`DONE_BUDGET` / `BLOCKED_EXTERNAL`）**：只统计有效提速轮次——次要算子满额保留最快版退场；**P0 核心算子禁自停**，触发 `BUDGET_ESCALATE` 须人签确认文件拍板；集群/配额故障附证挂起，不卡死其他项。
4. **防早停状态机与 L0–L4 验收门禁**：
   - `kso.yaml` 分区哈希：不可变契约段用 `contract_sha256` 强锁防篡改，集群运维命令用 `ops_sha256` 独立审计不误杀。
   - 单写租约（Token Lease）防并发写坏状态，支持满上下文不断卡暖交接（`kso lease handoff` → `claim`）。
   - `kso check-stop` 仅在 **S2 全部清零（`Cleared N/N`）且全部必选 `L0–L4` 门禁在当前干净 `git_head` 通过** 时返回 `EXIT=0` 放行释卡；任何 `reopen`（如 2D→3D 耦合重校露新气泡）或新提交自动作废旧 S3 记录。

## 5 分钟快速上手

```bash
# 1. 安装（Python >= 3.9，运行时仅依赖 PyYAML）
pip install -e ".[dev]"

# 2. 一键安装内置的 2 个解耦 Agent Skills（kso-optimize + gpu-profiler-triage）与可选防早停 hook
kso install --target all --with-hooks

# 3. 在你的算子工作区生成单真源配置文件 kso.yaml
kso init --template --project-name my-kernels --out kso.yaml

# 4. 初始化窗口状态并获取单写租约
kso init --config kso.yaml --window gpu_2d --session sess_01

# 5. 查看下一靶子、提交本轮实测并自动刷新 Roofline SVG/HTML/PNG 与多窗总看板
kso next --config kso.yaml --window gpu_2d --session sess_01
kso round --config kso.yaml --window gpu_2d --session sess_01 --input round1.json --render-png

# 6. 执行红线审计、L0–L4 验收门禁与释卡前最终检查
kso audit --config kso.yaml --window gpu_2d
kso gate --config kso.yaml --level L0_STATIC --window gpu_2d --session sess_01
kso check-stop --config kso.yaml --window gpu_2d
```

## 统一 CLI（`kso`）与 Python SDK

- **统一 CLI（11 条命令）**：`kso install`、`kso init`、`kso lease`、`kso next`、`kso round`、`kso gate`、`kso audit`、`kso board`、`kso override`、`kso check-stop`、`kso sol`。
- **Python 门禁 SDK**（`from kernel_sol_opt.gate import ...`）：`verify_real_data_manifest`（磁盘真实文件与 SHA-256 核验）、`check_forward_0ulp_tensors`、`check_backward_tolerance`、`abba_paired_benchmark_us`（冷 L2 清缓存 + ABBA 交替测速与 95% 置信区间）、`compute_paired_ci`。
- **2 个解耦 Skills（随 wheel 打包）**：
  - `kso-optimize`：开局扫配置（含当前支持的 TP/EP 并行与换卡 R0 补核）→ 人确认卡数 → 2D/3D 迭代打标 → 合并耦合重校与 L0–L4 释卡。
  - `gpu-profiler-triage`：可独立复用的 Hopper / Blackwell `ncu` + `nsys` 硬件瓶颈诊断手册。

## 目录结构

```text
kernel_sol_opt/
├── cli.py              # 统一 `kso` 命令行入口（11 条命令）
├── config.py           # `kso.yaml` v3 校验与分区 contract/ops 哈希
├── sol.py              # 2D/3D 双口径（理论底 + 实卡上限）SOL 计算器
├── gate.py             # 真实数据 manifest 磁盘核验、0-ULP/ABBA-CI SDK、L0–L4 门禁执行器
├── judge.py            # 默认 fail-closed 的 1 拦截 + 3 出口 Roofline 硬裁判
├── report.py           # 扁平无绿 2D/3D SVG/HTML 渲染、原生无头 Chrome PNG、多窗总看板
├── state.py            # 原子化 (target, gpu) 状态机、单写租约、S3 git_head 硬锁
├── audit.py            # 按 kso.yaml 执法的越界文件、禁环境变量、禁合成样本审计器
├── installer.py        # 跨客户端（Claude Code / Antigravity / Agents）skills 与 hook 安装器
├── data/gpu_specs.yaml # B200 / GB300 / H100 / H20 单真源硬件标定表
├── hooks/stop_guard.py # 多窗口防早停提醒 hook
└── skills/             # 内置 `kso-optimize`（4 份 MD）+ `gpu-profiler-triage`（3 份 MD）
```

## 参考与开源致谢

本工具链整合并工程化了以下公开开源项目与研究工作：
- **NVIDIA `NVlabs/kda`**（多阶段算子寻优与独立隔离裁判）
- **NVIDIA + Stanford `SOLAR` / `SOL-ExecBench`**（硬件物理光速建模与多核融合双屋顶）
- **MIT Han Lab `KernelWiki`** & **`ncu-report-skill`**（TMA / Warp 特化与 `ncu` Stall 诊断）
- **Meta `KernelEvolve`** & **`BBuf/KDA-Pilot`**（多路探索与失败台账沉淀）
- **Google DeepMind *How to Scale Your Model***、**ByteDance `FLUX` / `Triton-distributed`**、**DeepSeek `DeepEP` / `DeepGEMM`**、**Dao-AILab `FlashAttention-3/4` / `SonicMoE`**、**`FlashInfer`**、**`Liger-Kernel`**

## License

MIT

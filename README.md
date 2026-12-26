# kernel-sol-opt

> **Hardware-grounded Speed-of-Light (SOL) Roofline optimization, 2D/3D trend visualization, and multi-agent closed-loop verification harness for GPU kernels (Blackwell B200/GB300 & Hopper H100/H20).**

`kernel-sol-opt` 是一套面向高性能 GPU 算子（特别是要求**训推逐比特 0-ULP 一致**的 LLM / MoE / Attention 算子）的系统化寻优方法论与自动化裁判工具链：

- **四类算子物理光速（SOL）与双标尺算账**：覆盖 `2D 单核`、`无通信多核串行（SOLAR 双光速）`、`片上/稀疏耦合`、`3D 含跨卡通信重叠（≤1.15× 理想重叠底）`。
- **分卡独立 SOTA 锚点（严禁跨卡套阈值）**：为 `B200 (SM100)`、`GB300 (SM103)`、`H100 SXM (SM90)`、`H20 (SM90)` 分别维护实测校准与公网开源 SOTA 锚点。
- **三段式防放水停手闭环（硬编码在裁判脚本里）**：
  1. **到线 → `VERIFY_SOTA`（退出码 2 拒停）**：强制针对当前卡型联网核对最新开源 SOTA，若原定义偏低则修正停手线继续挖；
  2. **确认 SOTA 准确 → `PROBE_SOTA`（退出码 2 拒停）**：强制再多试 1 轮试探超越 SOTA，若挖出 `≥1.5%` 净增益则顺势继续挖；
  3. **多试 1 轮挖不出更好（`<1.5%`）→ `STOP_SOTA`（退出码 0）**：正式放行停手。
- **2D + 离线 WebGL 真 3D 实时趋势图**：自动串联历史 `round_*.json`，输出 `R0 → R1 → R2 → ...` 多轮爬坡折线、离线零 CDN 的可旋转 WebGL 真 3D Roofline 磨砂屋顶轨迹，以及 2× 高清 PNG 供优化 Agent 亲眼看图决策。
- **零侵入设计，随时可并入主算子仓库**：全包无硬编码绝对路径，可通过 `git subtree` 或作为 `tools/kernel-sol-opt/` 直接集成进 `Invariant-kernel` 等上游算子库。

## 仓库结构

```text
kernel-sol-opt/
├── docs/
│   └── METHODOLOGY.md          # 完整方法论总纲（0-ULP红线/四类终局/逐代通信硬件/6步多Agent闭环/三段式停手/开源出处）
├── hardware/
│   └── gpu_specs.yaml          # 分卡硬件规格、分卡停手下界与分卡开源 SOTA 锚点（B200/GB300/H100/H20）
├── kernel_sol_opt/
│   ├── sol_calc.py             # 四类算子物理光速与理论最小流量计算器
│   ├── roofline_judge.py       # 2D+WebGL 3D 实时趋势画图 + 三段式停手裁判
│   ├── gate_runner.py          # 0-ULP / 数值容差 + 同卡 ABBA 配对计时门禁骨架
│   ├── live_board.py           # 多窗实时轮次趋势聚合 HTML 看板
│   └── supervisor_audit.py     # 多 worktree 红线（0-ULP / 禁合成样本）静态巡检
├── contracts/
│   ├── subagent_opt_contract.md # 多 Agent 寻优统一执行契约
│   ├── spec_schema.md          # 算子目标 Spec 写法规范
│   └── examples/               # 示例 Spec、目标清单与轮次 JSON
└── tests/                      # 完整 pytest 单测（三段式状态机 / 分卡阈值 / 2D+3D 渲染）
```

## 快速上手

```bash
# 1. 安装（Python >= 3.10）
pip install -e ".[dev]"

# 2. 运行全套单测
pytest -q

# 3. 计算单个算子的物理光速（SOL）账本
sol-calc --spec contracts/examples/b200_moe_example.yaml

# 4. 运行 2D/3D 实时趋势与三段式停手裁判（加 --render-png 可由 Chrome 导出 2x PNG）
roofline-judge \
  --input contracts/examples/round_example.json \
  --targets contracts/examples/targets_example.json \
  --out-dir ./out_report
```

## 设计参考与开源致谢（References & Credits）

本仓库的方法论与工具链不是拍脑袋自造，而是站在以下公开开源项目与研究工作之上，针对**训推逐比特 0-ULP 一致**与**跨代 GPU（Hopper / Blackwell）2D+3D 闭环寻优**做的系统整合与工程化：

| 方向 | 参考开源项目 / 论文 | 在 `kernel-sol-opt` 中借鉴的核心做法 |
| --- | --- | --- |
| **自动寻优主线 & 独立裁判** | **NVIDIA [`NVlabs/kda`](https://github.com/NVlabs/kda)**（Kernel Development Assistant） | 五层代理分工（摸底 → 改码 → 剖析 → 验收 → 沉淀）与 **Isolated Judge**（Proposer / Judge 上下文彻底隔离，严防自测放水） |
| **物理光速（SOL）标尺** | **NVIDIA + Stanford SOLAR / SOL-ExecBench** | 物理光速建模与多核「不融合底 vs 融合底」双光速拆解（`sol_calc.py`） |
| **微架构百科 & `ncu` 剖析** | **MIT Han Lab [`KernelWiki`](https://github.com/mit-han-lab/KernelWiki)** & **[`ncu-report-skill`](https://github.com/mit-han-lab/ncu-report-skill)** | TMA / Warp 特化 / SMEM Bank / 寄存器压力 / PDL 调优清单与 `ncu` 硬件 Stall 根因归因 |
| **失败判死经验库** | **[`BBuf/KDA-Pilot`](https://github.com/BBuf/KDA-Pilot)** | 每轮失败与负优化路线强制沉淀进 `learnings.md`，避免多轮重复撞墙 |
| **多路进化赛马** | **Meta `KernelEvolve`**（2025/2026） | 同一热点并行探索 2–3 条异构路线（架构融合 / 分块流水 / 调度重叠），同卡冷 L2 ABBA 选优进化 |
| **无状态防失忆轮换** | **Stanford / Cognition `Kevin-32B`** | 多轮寻优屏蔽历史长日志，只传纯客观事实包 + ≤5 行 `ncu` 摘要 + 判死库 |
| **3D 通信 Roofline 与通信优化** | **Google DeepMind《*How to Scale Your Model*》** · **ByteDance `FLUX` / `Triton-distributed` / `FlashComm`** · **DeepSeek `DeepEP`** · **NVIDIA PTX ISA** | `max(T_local, T_comm)` 3D 重叠上限、Tile 级核内重叠、SM-free 低 SM 税搬运、机内去重+跨机分层，以及 Hopper/Blackwell 逐代硬件特性（NVLink4/5、SHARP v3/v4、`multimem`、PDL、IBGDA） |
| **汇编级微调与分卡 SOTA 锚点** | **NVIDIA `ncu` / `CompileIQ (ptxas ACF)` / `CUTLASS` / `cuBLASLt` / `TensorRT-LLM`** · **Dao-AILab `FlashAttention-3/4` / `SonicMoE` / `QuACK`** · **DeepSeek `DeepGEMM`** · **`FlashInfer`** · **`Liger-Kernel`** | 分卡（B200 / GB300 / H100 / H20）独立 SOTA 标尺与同卡同 shape 实测对拍（`hardware/gpu_specs.yaml`） |

## 集成进上游算子库（如 `Invariant-kernel`）

本仓库所有 CLI 均通过显式参数接收目标路径（`--specs` / `--targets` / `--out-dir` / `--live-dir`），无外部路径硬编码；待方法论与基准收敛后，可直接以子目录或 `git subtree` 方式合入 `tools/kernel-sol-opt/`。

## License

MIT

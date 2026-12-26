# GPU 算子物理光速（SOL）极致寻优：完整方法论与闭环协议

> 本文档是 `kernel-sol-opt` 的核心方法论总纲，回答四个工程根本问题：**① 数值与工程红线是什么；② 四类算子什么叫优化到极致；③ 如何按硬件瓶颈与架构代际对症下药；④ 多 Agent 如何以「到线 → 联网验 SOTA → 再探 1 轮」闭环迭代。**

---

## 一、最高红线：前向 & 通信 0-ULP 一致 + 分级真实验收

在训推一致（RL / SFT 零离策略漂移）场景下，**任何前向或通信优化，只要破坏逐比特一致（0-ULP），一律作废**：

1. **数学禁区（Judge 先审 0-ULP，再看性能）**：
   - 禁改 K 维归约切块、Attention 固定分段、固定归约树顺序（禁前向无序 `atomicAdd`、禁动态 Split-K、禁前向用 `multimem.ld_reduce` 替代固定归约树）；
   - 禁单边改变中间舍入点（若需调整必须训练与推理两侧同改）；
   - 禁按批量 `M` 切换数值不等价的加法路径。
2. **训练反向轨道（`backward_tol`）**：
   - 反向梯度**免 0-ULP**，放开算子融合、原子加与 `multimem.ld_reduce` 网内硬件归约，但须满足数值容差（如 `cos ≥ 0.9999`、`allclose`、0 NaN），且对标开源 SOTA **零税（≤ 1.00×）**。
3. **三级验收阶梯（低成本先拦，全绿再升级，严禁合成样本兜底）**：
   - **Light（纯 CPU，秒级）**：契约与无 GPU 逻辑测试、benchmark dry-run；
   - **Medium（单卡 GPU，分钟级）**：0-ULP 变批/训推对拍、`+1` 非对齐边界、CUDA Graph 捕获、真实非均匀负载（Zipf 空专家 / varlen）与同卡冷 L2 ABBA 配对计时；
   - **Heavy（全量矩阵 + 多卡端到端）**：全轴 benchmark（95% CI + 峰值显存）、推理引擎端到端 0-ULP 验证、多卡训练 profile breakdown 与端到端 RL 概率零差检验。

---

## 二、什么叫「优化到极致」？（四类算子终局 + 分卡 SOTA + 三段式停手闭环）

严禁拍脑袋喊“差不多了”，也严禁四张卡共用同一套百分比阈值（例如 H20 拐点仅 37 FLOP/B、极易喂饱 Tensor Core，实卡 GEMM 可达 95%，绝不能套用 B200 的 60%）。

### 2.1 四类算子终局标尺

| 算子类别 | 看哪张图 | 怎么算达标 | 常见误判 |
|---|---|---|---|
| **1. 纯单核 / 核内真融合** | 2D Roofline + 多轮 SOL% 趋势 | 达到**当前卡型**分档实用上限 **且** 追平/超全网开源最高 SOTA（前向允许 0–5% 合法 0-ULP 税，反向 0% 税） | 小批（`M≤256`）喂不饱 SM，不与大矩阵屋顶比，看延迟底 + 同 shape 开源对拍 |
| **2. 无通信多核串行** | 2D Roofline + 双光速拆解（不融合 vs 融合顶） | 单核已顶 **且** 把可保序消除的核间显存落盘吃掉（或理论剩余融合空间 `<12%`），且追平/超开源融合库（SonicMoE / TRT-LLM / Liger / QuACK） | 只看单核快但核间来回落显存，绝不算到顶 |
| **3. 片上 / 稀疏耦合** | 2D 空心点 + `ncu` 硬件剖析 | `ncu` 证实已撞共享内存 / 寄存器 / L2 / 指令发射上限 **且** 追平/超开源 SOTA（如 FlashMLA / FA4） | 光看 2D 吞吐低盲目硬改 |
| **4. 含跨卡通信 3D 混合** | 离线 WebGL 真 3D Roofline + 重叠倍数趋势 | 压低本地计算底并藏住通信：**实测整层耗时 ≤ 1.15× max(本地底, 通信底)** + 裸链路达标 + SM 税 `≤5%` + 小包看延迟底 + 固定归约树 0-ULP | 拿单卡提速当多卡结论；或慢通信底虚抬重叠率 |

### 2.2 三段式防放水停手闭环（硬编码在 `roofline_judge.py`）

```text
[未到线 OPEN] ──► 持续优化 + 每轮画 2D/3D 实时趋势图
      │
      ▼  首次到达当前卡型停手线
[Step 1: VERIFY_SOTA (exit 2 拒停)]
  强制针对【当前卡型 + 该算子】联网搜索最新开源 SOTA，并同卡同 shape 实测对拍：
  • 发现原定 SOTA 偏低？→ 当场修正 stop_pct 与 hardware/gpu_specs.yaml，退回 OPEN 继续挖！
  • 核实 SOTA 准确无误？→ 填入 sota_web_verified=true + oss_sota_source，进入 Step 2
      │
      ▼
[Step 2: PROBE_SOTA (exit 2 拒停)]
  强制再多试 1 轮，尝试突破现有 SOTA：
  • 多试 1 轮挖出 ≥ 1.5% 净增益？→ 保持 PROBE_SOTA，趁势继续挖下去！
  • 多试 1 轮挖不出更好（< 1.5%）？→ 放行 Step 3
      │
      ▼
[Step 3: STOP_SOTA (exit 0 放行)] ──► 正式停手交付
```

> **真撞物理墙停手（`STOP_WALL`）**：必须同时满足 ① 连续 2 轮采用**不同路线**净增益 `< 1.5%`；② 附真实 `ncu` / timeline 证据路径；③ 由**独立裁判（Judge）**签字确认（`judge_signed=true`）。

---

## 三、按硬件瓶颈与架构代际对症下药

### 3.1 五类硬件瓶颈工具箱

| 头号瓶颈 | 典型信号 | 优先对症手段 |
|---|---|---|
| **A. 显存搬运** | 屋顶左坡、DRAM 占比高、多核落盘 | 保序算子融合、原地累加、128-bit 向量化、L2 Swizzle、TMA 异步预取、一次性权重 `_EVICT_FIRST` |
| **B. 算力吃不满** | 屋顶下方、TC/SM 利用率低、尾波次 | 升级指令单元（WGMMA / `tcgen05` 2-CTA）、按 SM 数重选 `M/N` 切块 + 常驻核、多级双缓冲 + Warp 角色分工 |
| **C. 片上停顿** | `ncu` 报 bank 冲突、寄存器 spill、同步久 | SMEM Swizzle 消 bank 冲突、降寄存器活变量（`STACK == 0`）、Warp 级细同步、PDL 重叠尾头 |
| **D. 小批启动开销** | 耗时几十微秒、主机发射慢于 GPU | 拔掉隐式 host sync、预分配静态工作区、CUDA Graph 固化、小批专用 GEMV / 单波次 WGMMA / `swap_ab` |
| **E. 跨卡通信（3D）** | 实测远超 `max(本地, 通信)` 或拖慢本地 SM | Tile 级切细核内重叠（`FLUX`/`Triton-distributed`）、SM-free 搬运与低 SM 税（`DeepEP`）、机内去重再跨机分层 |

### 3.2 逐代 GPU 架构通信硬件特性与 0-ULP 红线

| 架构代际 | 关键通信硬件特性 | 前向 0-ULP 安全用法 | 训练反向（免 0-ULP）放开用法 |
|---|---|---|---|
| **Hopper (SM90)**<br/>H100 / H20 | NVLink 4（900 GB/s 双）、NVSwitch Gen3 + SHARP v3、PTX `multimem.st`/`multimem.ld_reduce`、IBGDA、TMA + Cluster DSMEM | `multimem.st` 硬件组播写（纯搬运无加法 0-ULP 安全）；P2P 直读 + 软件固定归约树；IBGDA 绕开 CPU | 全放开 `multimem.ld_reduce` 网内硬件归约与动态异步重叠 |
| **Blackwell (SM100/103)**<br/>B200 / GB300 | NVLink 5（1.8 TB/s 双）、NVSwitch Gen4 + SHARP v4（带显式 `acc_prec`）、机柜级 NVL72 统一域、PDL（`griddepcontrol`）、2-CTA `tcgen05` | `multimem.st` + Symmetric Memory 直写；PDL 消除前后核气泡；多节点优先探测 NVLink 域；前向仍禁 `multimem.ld_reduce` 替代固定树 | 全放开 SHARP v4 `multimem.ld_reduce`、PDL + 2-CTA + MegaKernel 融合通信 |

---

## 四、5 角色多 Agent 隔离对抗闭环

严禁单个 agent “左手打右手”或陷入锚定。单窗内部严格采用角色隔离 + 防锚定轮换：

1. **Coordinator**：维护纯客观事实包 `opt_dossier.md`（≤200 行，禁写主观归因），统一真卡冷 L2 ABBA 计时、跑 `roofline-judge` 亲眼看 2D/3D 趋势 PNG。
2. **Scout（按需，轻量模型）**：切入陌生模块时定位热点 `file:line` 并联网检索当前卡型的最新开源 SOTA。
3. **Proposer（主模型，只读隔离）**：基于客观事实包 + ≤5 行 `ncu` 瓶颈 + 失败教训，一次提出 **2–3 条异构激进路线**（带精确 `file:line` 与量化算账）。
4. **Judge（主模型，全新独立只读）**：独立回查源码、0-ULP 红线与净收益，逐条裁决 `ACCEPT / CONDITIONAL / REJECT` 并补 ≤2 个盲区；凡满 2 轮、实测打脸裁决或瓶颈转移，**强制销毁重起新 Judge**。
5. **Implementer ×2–3（并行写码）**：并行实现 Judge 放行的路线，交由 Coordinator 同卡冷 L2 ABBA 赛马选优，胜者立刻打干净 commit，败者记死因入 `learnings.md`。

---

## 五、一手公开开源参考出处

- **自动寻优代理主线与独立裁判**：NVIDIA `NVlabs/kda`（五层分工 + Isolated Judge）、`BBuf/KDA-Pilot`（`learnings.md` 失败经验判死库）
- **微架构百科与硬件剖析**：MIT Han Lab `mit-han-lab/KernelWiki` & `mit-han-lab/ncu-report-skill`、NVIDIA `Nsight Compute (ncu)` SOL 手册 & `CompileIQ (ptxas ACF)`
- **物理光速（SOL）与多核双光速模型**：NVIDIA + Stanford `SOLAR` / `SOL-ExecBench`（*Speed-of-Light Analysis for Runtime*）
- **3D 通信-计算重叠上限**：Google DeepMind《*How to Scale Your Model*》
- **带通信优化与硬件特性**：ByteDance `FLUX`、`Triton-distributed` / `FlashComm`、DeepSeek `DeepEP`、NVIDIA PTX ISA（`multimem` / IBGDA / PDL）
- **单卡算子开源 SOTA 基线**：Dao-AILab `FlashAttention-3/4` / `SonicMoE` / `QuACK`、DeepSeek `DeepGEMM`、`FlashInfer`、`Liger-Kernel`、`CUTLASS` / `cuBLASLt`、`TensorRT-LLM`
- **多路进化赛马与无状态清脑**：Meta `KernelEvolve`、Stanford / Cognition `Kevin-32B`

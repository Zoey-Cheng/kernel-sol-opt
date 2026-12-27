# kernel-sol-opt

**English** | [简体中文](README_zh.md)

> **Hardware-grounded 2D+3D Speed-of-Light (SOL) Roofline optimization, live visual boards, and fail-closed verification harness for GPU kernels (Blackwell B200/GB300 & Hopper H100/H20).**

`kernel-sol-opt` is a standalone, zero-intrusion optimization harness and skill pack for any external GPU kernel repository. It mounts onto your repo through a single config file (`kso.yaml`) and drives iterative, profiler-grounded optimization via one unified CLI (`kso`).

## Core Methodology (1-Page Overview)

1. **4 Kernel Categories & 2 Accuracy Tracks**:
   - **2D Single-GPU**: `single_2d` (compute/memory-bound kernels), `multi_serial` (multi-kernel fusion), `onchip_coupled` (register/SMEM-coupled kernels).
   - **3D Multi-GPU**: `comm_3d` (pure collectives such as TP AllReduce / SHARP and comm-compute overlap such as EP All-to-All + MoE).
   - **Tracks**: `forward_0ulp` enforces strict bitwise equality (`diff_bits == 0`, max `<=1.05x` OSS SOTA tax); `backward_tol` uses numerical tolerance (`allclose` + cosine) and must match or beat OSS SOTA (`<=1.00x`).
2. **Dual SOL Accounting (Theoretical Floor vs Calibrated Practical Roof)**:
   - **Theoretical chip/link peaks** (`gpu_specs.yaml`) serve exclusively as the anti-error **Top Intercept (`FLOOR_INVALIDATED`, `EXIT=4`)** when 2D exceeds `100.5%` (excluding launch floor `t_floor`) or 3D breaks its theoretical/empirical floor (`<0.995x`).
   - **Calibrated practical ceilings** (STREAM / cuBLASLt / DeepGEMM / empirical NVLink & IB) define the achievable `100%` roof for `DONE_SOL`—without arbitrary algorithm-factor discounts.
3. **SOTA Is a Floor, Never a Stop Line (`1 Intercept + 3 Exits`)**:
   - Falling below OSS SOTA blocks `DONE_SOL`; beating OSS SOTA still returns `EXIT=2` until a target clears one of three fail-closed exits (with `0` regression across both `vs_base_ci` and `vs_prev_ci` 95% Student-t CIs):
     - **`DONE_SOL`**: 2D `>=92%` practical ceiling (or small-M `<=1.15x t_floor`), 3D `<=1.03x` (CE/SHARP) or `<=1.05x` (SM-only), plus verified local `ncu`/`nsys` artifact SHA-256.
     - **`DONE_WALL`**: `>=2` distinct hypotheses in ledger + verified `dead_ends.jsonl` (same `(target, gpu, floor_revision)`) with incremental `vs_prev_ci.hi` gain `< max(1.5%, e2e_floor / e2e_share)`, plus profiler SHA-256 and independent Judge sign-off JSON.
     - **`DONE_BUDGET` / `BLOCKED_EXTERNAL`**: ACCEPT-only round cap retires non-P0 targets; P0 emits `BUDGET_ESCALATE` requiring a human confirmation file. External quota/cluster failures retire as `BLOCKED_EXTERNAL` with evidence.
4. **Fail-Closed State Machine & L0–L4 Release Ladder**:
   - Immutable contract fields in `kso.yaml` are locked via canonical `contract_sha256` (while mutable cluster/ops commands are tracked separately via `ops_sha256`).
   - Single-writer session leases prevent concurrent corruption and support warm context handoff without releasing GPUs.
   - `kso check-stop` returns `EXIT=0` (safe to release GPUs) **only** when S2 reaches `Cleared N/N` **and** every required `L0–L4` gate passed on the live clean `git_head`. Any `reopen` (e.g. post-merge 2D->3D coupling recheck) automatically invalidates prior S3 gates.

## 5-Minute Quickstart

```bash
# 1. Install package (Python >= 3.9, pure PyYAML runtime dep)
pip install -e ".[dev]"

# 2. Install the 2 decoupled agent skills (`kso-optimize` + `gpu-profiler-triage`) and optional stop hook
kso install --target all --with-hooks

# 3. Scaffold a single-source kso.yaml inside your kernel workspace
kso init --template --project-name my-kernels --out kso.yaml

# 4. Initialize a window state & acquire single-writer lease
kso init --config kso.yaml --window gpu_2d --session sess_01

# 5. Inspect active targets, run a judged round, refresh Roofline SVG/HTML/PNG + live board
kso next --config kso.yaml --window gpu_2d --session sess_01
kso round --config kso.yaml --window gpu_2d --session sess_01 --input round1.json --render-png

# 6. Run red-line audit, L0-L4 verification gates, and fail-closed GPU release check
kso audit --config kso.yaml --window gpu_2d
kso gate --config kso.yaml --level L0_STATIC --window gpu_2d --session sess_01
kso check-stop --config kso.yaml --window gpu_2d
```

## Unified CLI (`kso`) & SDK

- **CLI (11 commands)**: `kso install`, `kso init`, `kso lease`, `kso next`, `kso round`, `kso gate`, `kso audit`, `kso board`, `kso override`, `kso check-stop`, `kso sol`.
- **Python Gate SDK** (`from kernel_sol_opt.gate import ...`): `verify_real_data_manifest` (disk SHA-256 check), `check_forward_0ulp_tensors`, `check_backward_tolerance`, `abba_paired_benchmark_us` (cold-L2 flush + paired 95% CI), `compute_paired_ci`.
- **Two Decoupled Skills** (packaged inside the wheel):
  - `kso-optimize`: Campaign intake (`TP`/`EP`/arch mapping + R0 bring-up + upfront GPU confirmation), iterative S2 loop, and S3 merge/coupling/release.
  - `gpu-profiler-triage`: Standalone `ncu`/`nsys` bottleneck triage for Hopper & Blackwell.

## Architecture

```text
kernel_sol_opt/
├── cli.py              # Single `kso` entrypoint (11 commands)
├── config.py           # `kso.yaml` v3 schema, validator, partitioned contract/ops hashing
├── sol.py              # Dual theoretical & calibrated practical 2D/3D SOL calculator
├── gate.py             # Real-data manifest verifier, 0-ULP/tol/ABBA-CI SDK, L0-L4 runner
├── judge.py            # Fail-closed 1-Intercept + 3-Exits Roofline Judge
├── report.py           # Flat-palette 2D/3D SVG/HTML renderer, headless Chrome PNG, live board
├── state.py            # Atomic (target, gpu) state machine, leases, S3 git_head gate lock
├── audit.py            # Config-driven scope, env-prefix, and anti-synthetic auditor
├── installer.py        # Cross-client skills & multi-window stop-hook installer
├── data/gpu_specs.yaml # Single source of truth for B200 / GB300 / H100 / H20 specs
├── hooks/stop_guard.py # Multi-window stop reminder hook
└── skills/             # Packaged `kso-optimize` (4 MD) + `gpu-profiler-triage` (3 MD)
```

## References & Credits

Built on ideas from open-source GPU kernel engineering and research:
- **NVIDIA `NVlabs/kda`** (multi-stage kernel workflow & isolated Judge)
- **NVIDIA + Stanford `SOLAR` / `SOL-ExecBench`** (hardware Speed-of-Light modeling & multi-kernel dual roofs)
- **MIT Han Lab `KernelWiki`** & **`ncu-report-skill`** (TMA / warp specialization / `ncu` stall triage)
- **Meta `KernelEvolve`** & **`BBuf/KDA-Pilot`** (multi-route hypothesis exploration & dead-end memory)
- **Google DeepMind *How to Scale Your Model***, **ByteDance `FLUX` / `Triton-distributed`**, **DeepSeek `DeepEP` / `DeepGEMM`**, **Dao-AILab `FlashAttention-3/4` / `SonicMoE`**, **`FlashInfer`**, **`Liger-Kernel`**

## License

MIT

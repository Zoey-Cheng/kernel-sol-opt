# Workflow S0 -> S2: Intake, Baseline, and 2D/3D Optimization Loop

## S0 · Config Scan, TP/EP/Arch Initialization & Human Plan Confirmation

1. **Discover targets from model, architecture, and supported parallelism (`TP` / `EP`)**:
   - **TP changes** (`TP=1/2/4/8`): seed **2D** narrow-shape GEMM/QKV/MLP static tiling targets and **3D** fixed-leaf reduction-tree collectives preserving train/infer forward symmetry.
   - **EP changes** (intra-node EP, virtual multi-node, or true multi-node): seed **2D** per-rank routed-expert shapes (`E / EP`) and **3D** EP dispatch/combine overlap targets (NVLink direct vs inter-node NIC path).
   - **Same-arch / cross-arch GPU change**: seed SM-bucket tiling updates and missing arch backends. Defer unsupported parallel dimensions (e.g., unimplemented `SP`/`CP`) until repository support lands.
   - **R0 bring-up**: mark any target lacking a working backend or reduction tree with `needs_r0_bringup: true` in `kso.yaml`. It enters state `R0_PENDING` and must pass minimal `0-ULP` (or backward tol) correctness before speed rounds (`kso override r0-ready`).
2. **Present the GPU Confirmation Card before reserving GPUs**:
   - List 2D vs 3D targets, GPUs, tracks, `e2e_share`, priority (`P0/P1/P2`), and required GPU counts per window.
   - Offer **Option A (Parallel)** (separate worktrees simultaneously; requires post-merge 2D->3D coupling recheck) vs **Option B (Serial: 2D first, then 3D)** for GPU-constrained environments.
   - Wait for human confirmation of max concurrent GPUs and execution order.
3. **Initialize isolated worktrees & state**:
   - Create one `git worktree` per concurrent window with disjoint `owned_files` / `forbidden_files`.
   - Run `kso init --config kso.yaml --window <tag> --session <id>` and verify `kso audit --config kso.yaml --window <tag>` exits `0`.

## S1 · Real-Data Baseline & Hardware Roof

1. Verify `project.real_data_manifest` exists and passes `kso gate --config kso.yaml --level L0_STATIC --dry-run`.
2. Complete any `R0_PENDING` targets and promote them via `kso override r0-ready --config kso.yaml --window <tag> --session <id> --target <id>`.
3. Measure Round 0 real-data baseline latencies (`lat_base_us`) and raw `flops` / `bytes_fused` / `comm_bytes` on the target GPU.
   - **Same-fixture OSS SOTA**: Where an external industry library exists (`DeepGEMM`, `cuDNN`, `cuBLAS`, `FlashMLA`, `FA3/FA4`, `FLA`, `QuACK`, `NCCL`), benchmark it on the same fixture in S1 (even if non-0-ULP) and record `oss_sota: {lib, lat_us, preserves_0ulp}`. Never substitute internal R0 baselines or placeholder ratios.
   - **2D roof**: calibrated `practical_*` ceiling (STREAM / cuBLASLt / DeepGEMM) defines `100%` for `DONE_SOL` (`>=92%`); theoretical chip peak defines `FLOOR_INVALIDATED` (`>100.5%`, excluding launch floor `t_floor`). For composite ops (`multi_serial` / `onchip_coupled`), compute pre-hoc analytical `Unfused SOL` (`t_unfused_us`, `sub_kernels`, or `bytes_unfused`) and `fusion_gap_pct` upfront via `kso sol --spec <op.yaml>` (`fusion_priority: true` when `fusion_gap_pct >= 15%`).
   - **3D roof**: `max(t_floor, t_local_prac, t_comm_prac)` defines `1.00x` for `DONE_SOL` (`<=1.03x` CE/SHARP, `<=1.05x` SM-only); pre-hoc zero-overlap serial bound `T_ideal / max(T_floor, T_local + T_comm)` defines `unfused_sol_pct` and `fusion_gap_pct`; theoretical peak (`nvlink_uni_gb_s` / `ib_uni_gb_s`) or explicit `t_floor_empirical_us` defines `FLOOR_INVALIDATED` (`<0.995x`).
   - **Accounting basis changes**: Whenever FLOP/byte/baseline/floor definitions change mid-campaign, report all items under the new authoritative basis so `state.py` resets stale `best_*` via `metric_basis_sig`.

## S2 · Iterative 2D / 3D Target Clearing (`Cleared X/N`)

Each round focuses on **1–2 active targets** returned by `kso next`:

1. **Inspect board & profile**: Read the latest rendered Roofline PNG/SVG to select the highest-gap active target. Profile on real hardware (`ncu` for 2D, full-rank `nsys` + hotspot `ncu` for 3D; load `gpu-profiler-triage`).
2. **Propose a distinct hypothesis (Fusion + Overlap First)**:
   - When `fusion_gap_pct >= 15%` (2D or 3D) or `ncu`/`nsys` reveals serial idle bubbles between TMA, MMA, SFU, and comm engines, **prioritize Fusion (eliminating intermediate HBM round-trips) + Intra/Inter-kernel Overlap (Warp-Specialized / multi-stage pipelining / persistent CTA / comm-compute stream overlap compressing serial sums into `max`) FIRST** rather than micro-tuning tile sizes on an unfused serial kernel.
   - Assign a unique `hypothesis_id` (check `dead_ends.jsonl` to avoid repeating failed ideas; mark reverted fused prototypes with `fused_prototype: true`). For complex kernels, run isolated Proposer/Judge review before editing.
3. **Measure on real GPU (cold-L2 ABBA + 95% CI)**:
   - Pass accuracy gate first (`check_forward_0ulp_tensors` or `check_backward_tolerance` from `kernel_sol_opt.gate`).
   - Run cold-L2 alternating ABBA timing (`abba_paired_benchmark_us`) to obtain BOTH `vs_base_ci` (vs R0) and `vs_prev_ci` (vs previous best).
   - If a hypothesis does not beat the previous best, revert code and append a verified record (`target_id`, `gpu`, `floor_revision`, `hypothesis_id`, `vs_prev_ci`, `profiler_artifact`) to `dead_ends.jsonl`.
4. **Submit round to `kso round`**:
   ```bash
   kso round --config kso.yaml --window <tag> --session <id> --input rN.json --render-png
   ```
   - `EXIT=0`: Window `Cleared N/N` -> proceed to `merge_s3_release.md`.
   - `EXIT=2`: Inspect updated Roofline PNG/HTML and continue next round (`kso next` promotes next `QUEUED` target).
   - `EXIT=3`: Incomplete report (missing an `ACTIVE`/`REOPEN` target) -> fix input JSON.
   - `EXIT=4`: `FLOOR_INVALIDATED` -> audit FLOP/byte/comm accounting; state automatically bumped item `floor_revision` and isolated old hypotheses.

# Workflow S0 -> S2: Full Inventory, Two-Layer Split, Fusion Legality & 4-Engine SOL

## S0 · Full Op × Shape × Parallelism Inventory & Two-Layer Ownership

1. **Run `kso plan` to compute the live `op_family × shape_bucket × parallelism` topology before picking hotspots**:
   - Run `kso plan --repo <repo> [--topology topology.yaml] [--trace layer_trace.json] --gpu <gpu> --out plan.json --emit-kso-yaml kso.yaml` to automatically extract AST shared-base fan-in, prune barrel hubs, mine adjacent fusion pairs from real profiler traces, and order Layer 1 (Shared Base) -> Layer 2 (Model-Specific) -> 3D Overlap candidates.
   - Scan model specs, supported parallel topologies (`TP / EP`), and benchmark suites across **Prefill**, **Decode** (small-M), **Training Forward & Backward**, and **non-aligned (`+1` canary) shapes**.
   - **Parallelism spawns variants in BOTH dimensions**: 2D shape variants (`N/TP`, `E/EP` changing compute vs HBM regime) and 3D comm variants (`TP tree`, `EP intra/cross-node All2All`).
   - Tag every cell explicitly as `in_scope`, `deferred`, or `exempt` so a hotspot campaign is never mistaken for full-model coverage.
   - **S0.5 Single-Layer Real Trace**: Profile 1 real decoder/model layer on the target GPU (`nsys` / CUDA events) to extract real `layer_us`, `e2e_share`, and actual hotspot adjacency before calling `kso sol --spec` (never guess `e2e_share` or fuse low-share cold ops).
   - **R0 bring-up**: mark targets lacking a working backend or reduction tree with `needs_r0_bringup: true` (`R0_PENDING` until passing accuracy, then `kso override r0-ready`).
2. **Split ownership into Two Layers (Orthogonal to 2D/3D; Both Layers Follow Fig-2 Fusion Rules)**:
   - **Layer 1 · Shared Base** (*configurable toggle: ON for new GPU arch bring-up; default OFF for a new model on an already-tuned GPU*):
     - Standalone big ops (`Linear`, Large-M `MoE GEMM`, `RMSNorm`), cross-model common fused ops (`FA4`, `GDN`, `Small-M MoE`, fused `Selected LogProb`), and shared 3D comm overlaps (`TP tree`, `EP All2All`, `SHARP`).
     - Always-fused small ops (`Quant/Act/RoPE/Routing`, `base_class: "small_ref"`): keep as **0-ULP reference ONLY — blocked from S2 speed tuning**.
   - **Layer 2 · Model-Specific Layer** (*always ON*): reuse Layer 1 first; optimize only model-exclusive 2D fused ops (`Head VJP`, `GR`, `MLA`) or model-exclusive 3D topologies. Never pollute Layer 1 with single-model fusion logic.
3. **Present the GPU Confirmation Card & initialize isolated worktrees**:
   - List Layer 1/2 2D & 3D targets, GPUs, tracks, `e2e_share`, priority (`P0/P1/P2`), and GPU counts; offer **Parallel** vs **Serial (2D first, then 3D)** and wait for human approval.
   - Create disjoint `git worktree`s (`owned_files`/`forbidden_files`), run `kso init`, and confirm `kso audit` exits `0`.

## S1 · Official Broad Fusion Legality, Candidate Ranking & 4-Engine SOL

1. Verify `project.real_data_manifest` (`kso gate --level L0_STATIC --dry-run`) and promote any `R0_PENDING` targets.
2. **Official Broad Fusion Legality ("Default-Fusible" + 4 Hard Vetoes + Soft Reuse Boundary)** (*References: Apache TVM `OpPatternKind`, OpenXLA `instruction_fusion.h`, PyTorch TorchInductor `can_fuse/score_fusion`, Mirage OSDI'25 `arXiv:2405.05751`, FlashAttention-4 `arXiv:2603.05451`, NVIDIA SOLAR `arXiv:2606.26383`*):
   - Any adjacent subgraph defaults to **Fusible** (epilogue/prologue, multi-pass same-dim reductions, online-tiled contractions such as FlashAttention/recurrent chunks) unless blocked by one of 4 hard vetoes:
     1. **Global Sync / Cross-CTA / RAW·WAR Hazard (`global_cross_cta_barrier`, `comm_dependency_serialization`)**: forces a 2D cut; escalate to **3D cross-stream Overlap** (`max(T_local, T_comm)`).
     2. **On-Chip Capacity / Recomputation Explosion (`smem_tmem_reg_overflow`)**: intermediate tile/state exceeds SMEM/TMEM/register budget or causes severe register spill (SOLAR Cache-Aware boundary).
     3. **Unpreservable Forward `0-ULP` Semantics (`forward_0ulp_reduction_order`)**: cannot preserve deterministic reduction order or BF16 materialization boundaries even in registers/SMEM (*attempt Mode 1 glue fusion first; `backward_tol` is exempt*).
     4. **Empirical Regression (`fused_prototype_slower`)**: a real fused prototype regressed due to occupancy collapse or scheduling overhead (requires verified profiler artifact or `fused_prototype: true` dead-end).
   - **Soft Engineering Boundary (`shared_base_reuse_boundary`)**: do not duplicate an existing Layer 1 shared base; requires explicit `shared_base_target_id` in `fusion_audit`.
3. **Exact 4-Engine Candidate Selection (`kso sol --spec <op.yaml>`)**:
   - **4-Engine Fused SOL (100%)**: `T_SOL,fused = max(T_launch, T_TC, T_SFU/SIMT, T_HBM_min)` using calibrated `practical_*` ceilings (`DONE_SOL >= 92%`; theoretical peak without `t_floor` checks `FLOOR_INVALIDATED > 100.5%`).
   - **Exact Analytical Saving**: pass `candidates[]` and `layer_us` in `--spec` so `kso sol` computes exact `Delta_T(S) = T_unfused(S) - T_SOL,fused(S)` across all 4 engines (emitting an `l2_resident_warning` when intermediate tensors fit inside `l2_mb`, and supporting hybrid `nvlink_bytes` + `ib_bytes` on `comm_3d`), classifies `reuse_shared / vetoed / exempt / fuse_candidate`, and routes each candidate's `r1_strategy`.
   - **Multi-Bucket Verification**: for multi-shape targets (`buckets[]`), submit per-bucket measurements in `rN.json` so `judge.py` enforces zero per-bucket regression and worst-bucket SOL (never hide a bad bucket behind an aggregate scalar).
   - **Same-Fixture OSS SOTA**: benchmark external industry libraries (`DeepGEMM`, `cuDNN`, `cuBLAS`, `FlashMLA`, `FA3/FA4`, `FLA`, `QuACK`, `NCCL`) on the exact same fixture (`oss_sota: {lib, lat_us, preserves_0ulp}`).

## S2 · Unified 4-Step Single-Op Loop (`Cleared X/N`)

Each round focuses on **1–2 active targets** from `kso next`:

1. **R0 (Baseline + Pre-hoc SOL, Zero Speed Tuning)**: verify accuracy (`0-ULP` or `backward_tol`), record R0 latency, `unfused_sol_pct`, and `fusion_gap_pct`.
2. **R1+ Regime-Routed Optimization (Not Blind Fuse-First)**:
   - **HBM / launch-bound composite chains** (`fusion_gap_pct >= 15%`, `bottleneck_engine in {hbm, launch}`): fuse directly on **R1** (Mode 1: 0-ULP glue fusion; Mode 2: backward multi-branch VJP; Mode 3: shape-bucketed dynamic fusion) + intra-kernel pipelining.
   - **Compute-bound Layer 1 bases** (`bottleneck_engine in {tc, sfu, simt}`): stabilize the main compute engine first (acting as 0-ULP oracle), then fuse epilogues / online-tiled stages and overlap TMA/MMA/SFU engines via Warp-Specialization.
   - **3D comm / global ops**: overlap compute and comm streams (`max(T_local, T_comm)`).
   - Decompose remaining gaps via `gpu-profiler-triage` into (a) `dram_traffic_ratio > 1.0`, (b) engine serialization (`sum` vs `max`), (c) micro-arch stalls. Assign a unique `hypothesis_id` (tag reverted fused prototypes with `fused_prototype: true`).
3. **Measure on Real GPU (Cold-L2 ABBA + 95% CI) & Gate (`kso round`)**:
   - Pass accuracy before timing; record `vs_base_ci`, `vs_prev_ci`, `dram_actual_bytes` from NCU, `peak_memory_ratio` (`<=1.05x`), `saved_memory_ratio` (`<=1.015x`), `canary_plus1_ratio` (`<=1.25x`), and `benchmark_receipt_path` when contracted. Respect `l2_regime` (`cold_l2`/`hot_l2`) and the small-M knee guard (`small_m_knee_mb`).
   - Run `kso round --config kso.yaml --window <tag> --session <id> --input rN.json --render-png` (`EXIT=0` cleared -> `merge_s3_release.md`; `EXIT=2` continue; `EXIT=3` incomplete; `EXIT=4` `FLOOR_INVALIDATED`), and refresh the multi-session Command Board via `kso board --config kso.yaml --plan plan.json`.

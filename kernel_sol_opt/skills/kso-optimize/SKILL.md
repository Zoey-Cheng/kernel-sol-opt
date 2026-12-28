---
name: kso-optimize
description: End-to-end 2D+3D GPU kernel optimization campaign orchestrator and fail-closed Roofline loop backed by the `kso` CLI (`kernel-sol-opt`). Use when sweeping an architecture, model, or TP/EP parallel config, running iterative profiler-driven 2D/3D kernel optimization against calibrated hardware Speed-of-Light (SOL) ceilings, or executing post-merge coupling recheck and L0-L4 release gates.
---

# kso-optimize: Hardware-Grounded 2D+3D Kernel Optimization

Orchestrate multi-window GPU kernel optimization through one single-source config (`kso.yaml`) and one unified CLI (`kso`). Every round updates a shared-truth visual Roofline board (`Cleared X/N`) read by both humans and agents; stopping and GPU release are gated strictly by deterministic exit codes.

## Non-Negotiable Invariants

1. **Full op × shape × parallelism inventory & GPU confirmation**: Enumerate all model operator families across Prefill, Decode, Training Fwd/Bwd, and odd lengths together with supported TP/EP parallel variants (both 2D shape variants and 3D comm variants), split **Layer 1 Shared Base** (configurable bring-up toggle; always-fused small ops kept as 0-ULP reference only) vs **Layer 2 Model-Specific**, and get human approval on scope, max GPUs, and execution order before reserving cluster holds.
2. **Real data only**: Every accuracy check and timing run must reference `project.real_data_manifest` (verified on disk via SHA-256). Never use or fall back to synthetic/random tensors.
3. **Accuracy tracks & SOTA provenance**: `forward_0ulp` targets require bitwise `diff_bits == 0` (`<=1.05x` OSS SOTA tax max). `backward_tol` targets relax `0-ULP` and must match or beat OSS SOTA (`<=1.00x`). **Non-0-ULP industry SOTA libraries** (`DeepGEMM`, `cuDNN`, `cuBLAS`, `FlashMLA`, `FA3/FA4`, `FLA`, `QuACK`, `NCCL`) count as valid SOTA when benchmarked on the same fixture—record `oss_sota: {lib, lat_us, preserves_0ulp}` explicitly. **Never** use placeholders (`0.90`/`0.88`) or internal/old repo baselines as `ratio_vs_oss_sota`; omit (`null`) if no external library exists.
4. **SOTA is a floor, never a stop line; 4-Engine Fused SOL (100%) vs pre-hoc Unfused SOL**: Beating open-source SOTA never stops optimization. Define fused kernel SOL via the 4-engine hardware max `max(T_launch, T_TC, T_SFU/SIMT, T_HBM_min)` (`100%`) and pre-hoc analytical **`Unfused SOL`** (`SOLAR`, arXiv:2606.26383)—**never** label a post-hoc `DONE_WALL` stop point as Local SOL. Apply the **Default-Fusible + 4 Hard Vetoes** legality rule, memory/zero-copy screen, and exact 4-engine ranking (`kso sol --spec`), enforce hard Peak/Saved memory (`<=1.05x`/`<=1.015x`), `+1` unaligned canary (`<=1.25x`), small-M knee guard, and optional `benchmark_receipt` gates in `judge.py`, and fail-closed `fusion_audit` before `DONE_WALL` when `fusion_gap_pct >= 15%`. Only `kso round` exit `0` (`Cleared N/N`) + valid `L0-L4` gates at the live clean `git_head` unlock `kso check-stop` (`EXIT=0`).
5. **Isolated worktrees & lease**: Never edit the primary checkout directly; always pass `--session <id>` on mutating `kso` commands. Never push or open upstream PRs without explicit human approval.

## Stage Router (Load Only the Active Reference)

| Phase | Load Reference | Goal |
|---|---|---|
| Intake, TP/EP/Arch Scan, R0 Bring-up, S1 Baseline, S2 2D/3D Loop | [workflow_s0_s2.md](references/workflow_s0_s2.md) | Build `kso.yaml`, confirm GPUs, run cold-L2 ABBA rounds until `Cleared N/N` |
| Accuracy Tracks, 1-Intercept + 3-Exits, Adversarial Review, Warm Handoff | [tracks_and_adversarial.md](references/tracks_and_adversarial.md) | Enforce fail-closed stop rules, Proposer/Judge isolation, and context handoff |
| Hardware Profiling (`ncu` / `nsys`) | Independent skill `gpu-profiler-triage` | Diagnose 2D stall regimes and 3D multi-GPU comm bubbles |
| Merge, 2D->3D Coupling Recheck, L0-L4 Gates, GPU Release | [merge_s3_release.md](references/merge_s3_release.md) | Merge branches, reopen newly exposed 3D bubbles, pass S3 gates, release GPUs |

> Do **not** preload `merge_s3_release.md` while actively iterating in S0-S2.

## Unified `kso` CLI Reference (13 Commands)

| Command | Purpose |
|---|---|
| `kso plan --repo . [--topology topology.yaml] [--trace trace.json] [--gpu b200] [--emit-kso-yaml kso.yaml]` | AST dependency scan + hub pruning + real trace fusion mining -> ordered 2D/3D/Fuse queue & `kso.yaml` |
| `kso install --target claude\|antigravity\|agents\|all [--with-hooks]` | Install packaged skills and optional stop/context hooks |
| `kso init --template [--out kso.yaml]` | Scaffold single-source `kso.yaml` v3 workspace contract |
| `kso init --config kso.yaml --window <tag> --session <id>` | Lock `contract_sha256`, acquire lease, initialize `(target, gpu)` ledger |
| `kso next --config kso.yaml --window <tag> [--session <id>]` | Resume, print status, and promote up to 2 `ACTIVE` targets |
| `kso round --config kso.yaml --window <tag> --session <id> --input rN.json [--render-png]` | Judge round (fail-closed), render SVG/HTML/PNG, sync state, refresh live board (`EXIT 0/2/3/4`) |
| `kso gate --config kso.yaml --level L0_STATIC..L4_E2E [--window <tag> --session <id>]` | Verify `real_data_manifest` on disk, run declared command, record `git_head` |
| `kso audit --config kso.yaml [--window <tag>]` | Enforce `owned_files`, `forbidden_files`, env prefixes, anti-synthetic rules |
| `kso board --config kso.yaml [--plan plan.json] [--render-png]` | Regenerate multi-session 3-Tab Command Board (Windows + Candidate Matrix + 2D/3D Roofline) |
| `kso override <r0-ready\|reopen\|reopen-affected\|block\|escalate\|abort> ...` | Audited state transitions (reopen invalidates stale S3 gates) |
| `kso lease <acquire\|renew\|release\|handoff\|claim> ...` | Manage single-writer fenced lease (`--handoff-token` for claim) |
| `kso handoff <status\|job\|prepare\|execute\|rollback> ...` | Check context health (`EXIT 0/10/11/12`), track detached GPU jobs, fence & rotate sessions |
| `kso check-stop --config kso.yaml --window <tag>` | Fail-closed GPU release gate (`EXIT=0` only when S2 cleared AND S3 gates valid) |
| `kso sol --spec <op.yaml>` | Standalone theoretical & practical SOL calculator |

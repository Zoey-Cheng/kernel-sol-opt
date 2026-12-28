# Accuracy Tracks, Stop Rules, Adversarial Review & Warm Handoff

## Accuracy Tracks & OSS SOTA Role

| Track | Correctness Requirement | OSS SOTA Floor |
|---|---|---|
| `forward_0ulp` | Strict bitwise equality (`diff_bits == 0` via `uint8` XOR) | `ratio_vs_oss_sota <= 1.05` (max 5% invariance tax) |
| `backward_tol` | Numerical tolerance (`allclose` + `cosine >= 0.9999`) | `ratio_vs_oss_sota <= 1.00` (must match or beat SOTA) |

- **SOTA is a floor, never a stop line**: Falling below SOTA blocks `DONE_SOL`. Beating SOTA still returns `EXIT=2` until a target clears one of the 3 exits below.
- **SOTA Provenance (Non-0-ULP Industry Libraries Included)**: Any external industry SOTA library (`DeepGEMM`, `cuDNN`, `cuBLAS`, `FlashMLA`, `FA3/FA4`, `FLA`, `QuACK`, `NCCL`) benchmarked on the same fixture counts as valid SOTA even if `preserves_0ulp: false` (mark `preserves_0ulp` explicitly so the 0-ULP tax or speedup is transparent). Never submit placeholder ratios (`0.90`/`0.88`) or repo-internal R0/Triton baselines as `ratio_vs_oss_sota`; leave `null` when no equivalent external library exists or when not yet benchmarked.
- **Two-Layer SOL Integrity**: Always plot and report against the fixed chip Roofline SOL (theoretical + calibrated practical ceiling) as `100%`. Never normalize an operator-specific local wall (e.g., L2 wall or un-fused multi-kernel ceiling) to `100%`, and never fabricate local wall percentages without an explicit profiler-backed formula.

## 1 Intercept + 3 Exits (Fail-Closed in `kernel_sol_opt/judge.py`)

- **Top Intercept · `FLOOR_INVALIDATED` (`EXIT=4`)**:
  - 2D theoretical SOL `> 100.5%` (computed without `t_floor`), OR 3D `ratio_vs_theo_floor < 0.995` (vs theoretical chip/link peak or explicit empirical floor).
  - Never marks cleared; bumps item-level `floor_revision`, archives prior hypotheses, and forces re-anchoring.
- **Hard `REGRESSION` (`EXIT=2`)**:
  - Triggered whenever `min(vs_base_ci.hi, vs_prev_ci.hi) < 0.99` (guards against both below-R0 regression and silent regression from a prior speedup).
- **Exit 1 · `DONE_SOL`**:
  - 2D `>= 92%` calibrated `practical_*` ceiling (or `small_m_latency <= 1.15x t_floor`) + SOTA floor met; OR 3D `<= 1.03x` (`ce_sharp`) / `<= 1.05x` (`sm_only`).
  - **Mandatory proof**: existing local `ncu`/`nsys` artifact file with matching SHA-256 (`compute-sanitizer` is rejected).
- **Exit 2 · `DONE_WALL` (with Fail-Closed `fusion_audit` Gate)**:
  - History ledger + verified `dead_ends.jsonl` (filtered strictly by `(target_id, gpu, floor_revision)`) prove `>= 2` distinct `hypothesis_id`s with `vs_prev_ci.hi` gain `< max(1.5%, e2e_gain_floor_pct / e2e_share)`, PLUS verified profiler artifact SHA-256, PLUS independent Judge sign-off JSON file (`signed: true, verdict: "DONE_WALL"`).
  - **Fail-Closed `fusion_audit` Gate**: Whenever `unfused_sol_pct` is present, `fusion_gap_pct >= 15%`, and achieved efficiency has not broken past `unfused_sol_pct + 3.0%` (`sol_practical_pct` for 2D, `100 / ratio_vs_practical_overlap` for 3D), `judge.py` blocks `DONE_WALL` (returning `OPEN`, never silently falling through to `DONE_BUDGET`) unless a verified `fusion_audit` (attested by `judge_signoff` via `fusion_audit_verified: true` or embedded `fusion_audit`) proves BOTH:
    1. **Non-fusibility of intermediate tensors**: `non_fusible_reason_code` in `{smem_tmem_reg_overflow, global_cross_cta_barrier, forward_0ulp_reduction_order, fused_prototype_slower, comm_dependency_serialization, shared_base_reuse_boundary}` + `non_fusible_evidence` (`>=24` chars, non-placeholder); `fused_prototype_slower` additionally requires a verified `prototype_profiler_artifact` or a `dead_ends.jsonl` entry with `fused_prototype: true` and `gain_ub <= 0`; `shared_base_reuse_boundary` additionally requires a non-placeholder `shared_base_target_id` or `shared_base_module`.
    2. **Intra/Inter-kernel Overlap**: `overlap_attempted: true` + `overlap_mechanism` in `{warp_specialized_tma_mma, multistage_async_cp, pingpong_sfu_mma, comm_compute_stream_overlap, persistent_cta_pipeline}` + `overlap_evidence` (`>=24` chars) + local verified `overlap_profiler_artifact` (`ncu`/`nsys` SHA-256, never `compute-sanitizer`).
  - **Anti-Drop Protection**: Within a `floor_revision` (locked to durable state), `judge.py` inherits the maximum prior `fusion_gap_pct` so omitting or shrinking `t_unfused_us` on later rounds cannot bypass `fusion_audit`. Atomic kernels without `unfused_sol_pct` or pure 3D comm (`t_local_us == 0`) are automatically exempt.
- **Exit 3 · `DONE_BUDGET` / `BLOCKED_EXTERNAL`**:
  - Only `route_accepted: true` rounds consume budget. Non-P0 targets retire at cap as `DONE_BUDGET`.
  - **P0 targets cannot self-retire**: they emit `BUDGET_ESCALATE` and require human approval via `kso override escalate --confirm-file <path>` (either retire or `--extend-budget <N>`).
  - External quota/cluster failures require verifiable evidence (`>=16` chars) via `kso override block`.

## Isolated Proposer vs Judge Protocol

- Use two isolated contexts (separate subagent `conversationId`s) when optimizing complex kernels or signing `DONE_WALL`.
- Feed only objective facts: hardware metrics, `ncu`/`nsys` summary (`<=5` lines), exact `file:line`, and `dead_ends.jsonl`—never conclusions.
- Rotate to a fresh Judge after 2 rounds or whenever live hardware results contradict a prior verdict.

## Non-Disruptive Context Rotation & Auto-Handoff (Zero Idle GPU Waste)

Long-horizon GPU optimization sessions degrade after repeated compactions ("context anxiety" and loss of rejected-hypothesis memory). Rotate cleanly at round boundaries **without killing detached remote GPU runs**:

1. **Track detached remote jobs**: When dispatching an async remote benchmark/profiler/keepalive, register it with `kso handoff job register --config kso.yaml --window <tag> --session <id> --job-id <jid> --kind bench|ncu|nsys|gate|keepalive --code-ref <ref> --result-path <path> --poll-cmd "<readonly_poll>"`.
2. **Check context health after every round**: Run `kso handoff status --config kso.yaml --window <tag>` (`EXIT=0` OK, `10` WARN, `11` MUST_ROTATE, `12` cooldown/cap). Optional `context_guard.py` hook (`kso install --with-hooks`) monitors `PreInvocation`/`PreCompact` non-intrusively.
3. **Fence & rotate safely**: When `MUST_ROTATE` triggers and `campaign_status != COMPLETED`, run `kso handoff execute --config kso.yaml --window <tag> --session <old_id> --allow-dirty` (or `--wip-commit`). This atomically fences the old lease (expired TTL never auto-unfences), snapshots dirty worktree diff into `runs_dir`, generates a concise `<=80`-line handoff doc + `<=25`-line boot prompt, and spawns the successor with explicit `session.model` (or prints the manual prompt).
4. **Successor boot & harvest**: The fresh session runs `kso lease claim --handoff-token <tok>` (bumping `generation`) and `kso next`, polls any listed detached `inflight_jobs` first, marks them via `kso handoff job complete`, and continues S2/S3 seamlessly. Old session exits cleanly (`stop_guard.py` permits exit once fenced).

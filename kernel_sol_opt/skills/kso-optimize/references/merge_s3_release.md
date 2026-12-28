# Merge, 2D->3D Coupling Recheck, L0-L4 Gates & GPU Release

Load this file ONLY after optimization windows reach `s2_cleared == true` (`Cleared N/N`).

## 1. Cross-Window Merge (Skip if Run Serially)

1. Verify every window is clean (`git status`) and passes `kso audit --config kso.yaml`.
2. Merge branches in order: shared infrastructure -> 2D single-GPU window(s) -> 3D multi-GPU window(s).
3. Consolidate `dead_ends.jsonl` across windows so future campaigns inherit dead-end knowledge.

## 2. Post-Merge 2D -> 3D Coupling Recheck

Accelerating 2D kernels shortens `T_local`, which can expose previously hidden communication bubbles inside 3D overlap kernels:
1. Run `kso override reopen-affected --config kso.yaml --window <3d_tag> --session <id> --changed-files <merged_2d_files> --apply` (path-segment matched via `depends_files`; omit `--apply` only for dry-run preview).
2. Re-measure affected 3D overlap kernels and capture an `nsys` trace on the merged tree.
3. For 3D windows with `depends_windows` declared in `kso.yaml`, `kso check-stop` automatically blocks GPU release until all listed prerequisite 2D windows reach `s2_cleared == true`.
4. If any 3D kernel regresses or drops out of `<=1.03x` / `<=1.05x`, explicitly reopen ONLY that target:
   ```bash
   kso override reopen --config kso.yaml --window <3d_tag> --session <id> \
     --target <id> --reason "Post-merge 2D speedup exposed comm bubble (ratio 1.14x)"
   ```
   Reopening automatically rolls state back to `S2_SEARCH_LOOP` and invalidates prior S3 gates; return to `workflow_s0_s2.md` for only the reopened target(s).

## 3. Declarative L0 -> L4 Verification Ladder (`kso gate`)

Run every gate declared in `kso.yaml` (`gates{L0_STATIC..L4_E2E}`) on a clean git tree (all changes committed first):

```bash
kso gate --config kso.yaml --level L0_STATIC --window <tag> --session <id>
kso gate --config kso.yaml --level L1_OP_2D --window <tag> --session <id>
kso gate --config kso.yaml --level L2_OP_3D --window <tag> --session <id>
# Run L3_ENGINE_INFER, L3_ENGINE_TRAIN, L4_E2E as configured in kso.yaml
```

- `kso gate` verifies `project.real_data_manifest` SHA-256 on disk before running each command and records the live `git_head`.
- Wire `L0_STATIC`..`L4_E2E` directly to the host repo's release ladder: CPU contract tests (`L0`), AST/dependency impact test selector + affected GPU unit tests (`L1`/`L2`), full parameter-bucket & odd-length (`+1` canary) kernel benchmarks, and engine/training/RL E2E suites (`L3`/`L4`).
- Any subsequent code edit or commit makes prior S3 gate records stale (`kso check-stop` rejects stale `git_head` or dirty worktrees).

## 4. Fail-Closed GPU Release (`kso check-stop`)

```bash
kso check-stop --config kso.yaml --window <tag>
```

- `EXIT=0` confirms BOTH `s2_cleared == true` AND all `required_s3_gates` passed at the live clean `git_head`.
- Only after `EXIT=0`, execute `hardware.stop_cmd` from `kso.yaml` to release cluster GPUs, verify `hardware.list_cmd` reports `0` active jobs, and run `kso lease release`.
- Never push or open upstream PRs without explicit human approval.

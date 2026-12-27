"""Full cold-start E2E test simulating a brand-new external git repo from S0 -> S4 via `kso` CLI."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml

from kernel_sol_opt.cli import main as kso_main
from kernel_sol_opt.gate import sha256_file


def test_full_cold_start_s0_to_s4_e2e(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "external_kernel_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=repo, check=True)
    (repo / "src" / "kernels").mkdir(parents=True)
    (repo / "src" / "kernels" / "moe_fp8.py").write_text("def moe(x): return x\n", encoding="utf-8")
    (repo / "data").mkdir()
    sample = repo / "data" / "real_eval_batch.bin"
    sample.write_bytes(b"real-captured-activations-v1")
    (repo / "data" / "real_data_manifest.json").write_text(
        json.dumps({"files": [{"path": "real_eval_batch.bin", "sha256": sha256_file(sample)}]}),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # 1. Install packaged skills + stop hook to isolated dest
    skills_dest = tmp_path / "installed_skills"
    assert kso_main(["install", "--dest", str(skills_dest), "--with-hooks"]) == 0
    assert (skills_dest / "kso-optimize" / "SKILL.md").is_file()
    assert (skills_dest / "gpu-profiler-triage" / "SKILL.md").is_file()
    assert (skills_dest.parent / "kso_hooks" / "stop_guard.py").is_file()

    # 2. Scaffold kso.yaml template & customize for clean local E2E run
    kso_yaml = repo / "kso.yaml"
    assert kso_main(["init", "--template", "--project-name", "ext-demo", "--out", str(kso_yaml)]) == 0
    cfg = yaml.safe_load(kso_yaml.read_text(encoding="utf-8"))
    cfg["windows"] = [
        {
            "tag": "gpu_2d",
            "title": "External 2D Window",
            "worktree": ".",
            "state_file": "./kso_runs/state_2d.json",
            "gpus": ["h100_sxm"],
            "owned_files": ["src/kernels/"],
            "forbidden_files": ["src/comm/"],
            "targets": [
                {
                    "id": "t_fast",
                    "name": "Fast GEMM",
                    "category": "single_2d",
                    "precision": "fp8",
                    "track": "forward_0ulp",
                    "gpus": ["h100_sxm"],
                    "priority": "P0",
                    "e2e_share": 0.30,
                    "needs_r0_bringup": True,
                    "depends_files": ["src/kernels/moe_fp8.py"],
                },
                {
                    "id": "t_queued",
                    "name": "Queued Norm",
                    "category": "single_2d",
                    "op_subtype": "hbm_norm",
                    "precision": "bf16",
                    "track": "forward_0ulp",
                    "gpus": ["h100_sxm"],
                    "priority": "P1",
                    "e2e_share": 0.15,
                },
            ],
        }
    ]
    cfg["gates"] = {
        "L0_STATIC": {"gpus": 0, "required_for_s3": True, "cmd": "python3 -c 'print(\"L0 ok\")'"},
        "L1_OP_2D": {"gpus": 1, "required_for_s3": True, "cmd": "python3 -c 'print(\"L1 ok\")'"},
    }
    kso_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    subprocess.run(["git", "add", "kso.yaml"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add kso.yaml"], cwd=repo, check=True, capture_output=True)

    # 3. Init window (t_fast is R0_PENDING, t_queued is ACTIVE) & promote R0
    assert kso_main(["init", "--config", str(kso_yaml), "--window", "gpu_2d", "--session", "s_a", "--max-active", "1"]) == 0
    assert kso_main(["override", "r0-ready", "--config", str(kso_yaml), "--window", "gpu_2d", "--session", "s_a", "--target", "t_fast"]) == 0
    assert kso_main(["next", "--config", str(kso_yaml), "--window", "gpu_2d", "--session", "s_a"]) == 0

    # 4. Warm handoff to new session s_b
    assert kso_main(["lease", "handoff", "--config", str(kso_yaml), "--window", "gpu_2d", "--session", "s_a", "--reason", "ctx_full"]) == 0
    assert kso_main(["lease", "claim", "--config", str(kso_yaml), "--window", "gpu_2d", "--session", "s_b"]) == 0

    # 5. Round 1: clear BOTH targets with real profiler artifact -> EXIT=0, live board generated
    prof = repo / "ncu_r1.rep"
    prof.write_text("ncu metrics valid", encoding="utf-8")
    part = {"tool": "ncu", "path": str(prof), "sha256": sha256_file(prof)}
    r1_path = repo / "r1.json"
    r1_path.write_text(
        json.dumps(
            {
                "gpu": "h100_sxm",
                "round": 1,
                "items": [
                    {
                        "id": "t_fast",
                        "flops": 1.7776e11,
                        "bytes_fused": 1e7,
                        "lat_base_us": 130.0,
                        "lat_cur_us": 100.0,
                        "vs_base_ci": {"lo": 1.28, "hi": 1.32},
                        "vs_prev_ci": {"lo": 1.28, "hi": 1.32},
                        "ratio_vs_oss_sota": 0.99,
                        "profiler_artifact": part,
                    },
                    {
                        "id": "t_queued",
                        "flops": 1e8,
                        "bytes_fused": 3.02e8,
                        "lat_base_us": 140.0,
                        "lat_cur_us": 100.0,
                        "vs_base_ci": {"lo": 1.38, "hi": 1.42},
                        "vs_prev_ci": {"lo": 1.38, "hi": 1.42},
                        "ratio_vs_oss_sota": 0.98,
                        "profiler_artifact": part,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert kso_main(["round", "--config", str(kso_yaml), "--window", "gpu_2d", "--session", "s_b", "--input", str(r1_path)]) == 0
    assert (repo / "kso_runs" / "live_board.html").is_file()
    assert (repo / "kso_runs" / "gpu_2d" / "r1" / "h100_sxm_r1_roofline.svg").is_file()

    # 6. Clean repo (add untracked test artifacts to .gitignore so worktree is clean)
    (repo / ".gitignore").write_text("kso_runs/\nncu_r1.rep\nr1.json\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "ignore runs"], cwd=repo, check=True, capture_output=True)

    # 7. check-stop MUST fail before S3 gates, then pass after audit + L0 + L1!
    assert kso_main(["check-stop", "--config", str(kso_yaml), "--window", "gpu_2d"]) == 2
    assert kso_main(["audit", "--config", str(kso_yaml), "--window", "gpu_2d"]) == 0
    assert kso_main(["gate", "--config", str(kso_yaml), "--level", "L0_STATIC", "--window", "gpu_2d", "--session", "s_b"]) == 0
    assert kso_main(["gate", "--config", str(kso_yaml), "--level", "L1_OP_2D", "--window", "gpu_2d", "--session", "s_b"]) == 0
    assert kso_main(["check-stop", "--config", str(kso_yaml), "--window", "gpu_2d"]) == 0
    assert kso_main(["lease", "release", "--config", str(kso_yaml), "--window", "gpu_2d", "--session", "s_b"]) == 0
    capsys.readouterr()

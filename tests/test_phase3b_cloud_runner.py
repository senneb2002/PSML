from __future__ import annotations

import json
import os
import stat
import uuid
import zipfile
from pathlib import Path

from plastic_lab.config import load_phase1_config
from scripts.package_phase3_artifacts import infer_config_path, package_phase3_artifacts


def test_cloud_script_exists_and_is_executable() -> None:
    path = Path("scripts/run_phase3b_cloud.sh")
    content = path.read_text(encoding="utf-8")

    assert path.exists()
    assert content.startswith("#!/usr/bin/env bash")
    assert 'CONFIG="${CONFIG:-${CONFIG_PATH:-configs/phase3b_harder_symbolic_ranking_gpu.yaml}}"' in content
    assert 'echo "working_directory=$(pwd)"' in content
    assert "python --version" in content
    assert 'python scripts/package_phase3_artifacts.py \\' in content
    assert '--config "${CONFIG}"' in content
    if os.name != "nt":
        assert path.stat().st_mode & stat.S_IXUSR


def test_phase3b_gpu_config_parses() -> None:
    config = load_phase1_config("configs/phase3b_harder_symbolic_ranking_gpu.yaml")

    assert config.trainer == "peft"
    assert config.task_data_path.as_posix() == "data/benchmarks/phase3b_harder_symbolic"
    assert config.adapter_config["device"] == "cuda"
    assert config.adapter_config["local_files_only"] is False
    assert config.adapter_config["model_name_or_path"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert len(config.candidate_generators) == 6
    assert config.adapter_config["dry_run_pruning"] is False
    assert config.phase2_advisor["enabled"] is True


def test_cloud_docs_include_windows_hf_jobs_and_upload_envs() -> None:
    docs = Path("docs/cloud_runs.md").read_text(encoding="utf-8")

    assert "HF_REPO_ID" in docs
    assert "HF_TOKEN" in docs
    assert '& "$env:APPDATA\\Python\\Python314\\Scripts\\hf.exe" jobs run' in docs
    assert "python scripts/smoke_phase3b_cloud.py" in docs


def test_artifact_packager_collects_fake_phase3b_files() -> None:
    tmp_path = _workspace_tmp()
    run_id = "phase3b_cloud_fixture"
    config_path = tmp_path / "config.json"
    reports_dir = tmp_path / "reports"
    outcomes_dir = tmp_path / "data" / "outcomes"
    logs_dir = tmp_path / "logs"
    results_dir = tmp_path / "results" / "phase1"
    artifacts_dir = tmp_path / "artifacts"
    for path in [reports_dir, outcomes_dir, logs_dir, results_dir]:
        path.mkdir(parents=True)
    config_path.write_text(json.dumps({"run": {"run_id": run_id}}), encoding="utf-8")
    (reports_dir / "phase3b_harder_symbolic_ranking_report.md").write_text("# report\n", encoding="utf-8")
    (outcomes_dir / "phase3b_fixture_outcomes.jsonl").write_text("{}\n", encoding="utf-8")
    (outcomes_dir / "phase1_candidate_outcomes.jsonl").write_text("{}\n", encoding="utf-8")
    (logs_dir / f"{run_id}.log").write_text("log\n", encoding="utf-8")
    _write_fake_result(results_dir / f"{run_id}.json", run_id)

    manifest = package_phase3_artifacts(
        run_id=run_id,
        config_path=config_path,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        outcomes_dir=outcomes_dir,
        logs_dir=logs_dir,
        results_dir=results_dir,
        upload=False,
    )

    zip_path = Path(manifest["zip_path"])
    manifest_path = Path(manifest["manifest_path"])
    assert zip_path.exists()
    assert manifest_path.exists()
    assert manifest["selected_adapter_metadata"]["selected_candidate_id"] == f"{run_id}-rank4_lora"
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
    assert any(name.endswith("phase3b_harder_symbolic_ranking_report.md") for name in names)
    assert any(name.endswith("phase3b_fixture_outcomes.jsonl") for name in names)
    assert not any(name.endswith("phase1_candidate_outcomes.jsonl") for name in names)
    assert f"artifacts/selected_adapter_metadata_{run_id}.json" in names


def test_artifact_upload_skips_cleanly_without_hf_env(monkeypatch) -> None:
    tmp_path = _workspace_tmp()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    run_id = "phase3b_no_upload"
    config_path = tmp_path / "config.json"
    results_dir = tmp_path / "results" / "phase1"
    results_dir.mkdir(parents=True)
    config_path.write_text("{}", encoding="utf-8")
    _write_fake_result(results_dir / f"{run_id}.json", run_id)

    manifest = package_phase3_artifacts(
        run_id=run_id,
        config_path=config_path,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        outcomes_dir=tmp_path / "outcomes",
        logs_dir=tmp_path / "logs",
        results_dir=results_dir,
        upload=True,
    )

    assert manifest["upload"]["attempted"] is False
    assert manifest["upload"]["skipped"] is True
    assert "missing" in manifest["upload"]["reason"]


def test_artifact_packager_infers_phase3_configs() -> None:
    assert infer_config_path("phase3b_cloud_1") == Path("configs/phase3b_harder_symbolic_ranking_fast.yaml")
    assert infer_config_path("phase3a_symbolic_1") == Path("configs/phase3a_symbolic_candidate_expansion.yaml")
    assert infer_config_path("anything", "configs/custom.yaml") == Path("configs/custom.yaml")


def test_artifact_packager_inference_error_has_examples() -> None:
    try:
        infer_config_path("unknown_run")
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected ValueError")

    assert "Could not infer --config" in message
    assert "configs/phase3b_harder_symbolic_ranking_fast.yaml" in message
    assert "configs/phase3a_symbolic_candidate_expansion.yaml" in message


def test_artifact_packager_uses_inferred_config_when_missing() -> None:
    tmp_path = _workspace_tmp()
    run_id = "phase3b_inferred_config"
    results_dir = tmp_path / "results" / "phase1"
    results_dir.mkdir(parents=True)
    _write_fake_result(results_dir / f"{run_id}.json", run_id)

    manifest = package_phase3_artifacts(
        run_id=run_id,
        config_path=None,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        outcomes_dir=tmp_path / "outcomes",
        logs_dir=tmp_path / "logs",
        results_dir=results_dir,
        upload=False,
    )

    assert manifest["config_path"] == "configs/phase3b_harder_symbolic_ranking_fast.yaml"
    assert Path(manifest["zip_path"]).exists()


def _write_fake_result(path: Path, run_id: str) -> None:
    path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "selected_candidate_id": f"{run_id}-rank4_lora",
                "active_checkpoint_id": f"{run_id}-rank4_lora",
                "checkpoint_path": f"checkpoints/{run_id}/rank4_lora",
                "candidate_evaluations": [
                    {
                        "candidate": {
                            "id": f"{run_id}-rank4_lora",
                            "adapter_config": {
                                "model_name_or_path": "HuggingFaceTB/SmolLM2-135M-Instruct",
                                "rank": 4,
                                "alpha": 4,
                                "learning_rate": 0.0002,
                                "max_steps": 4,
                            },
                            "metadata": {
                                "candidate_recipe": "rank4_lora",
                                "adapter_size_bytes": 1234,
                            },
                        },
                        "selection": {"selected": True},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _workspace_tmp() -> Path:
    path = Path("test_runs") / uuid.uuid4().hex
    path.mkdir(parents=True)
    return path

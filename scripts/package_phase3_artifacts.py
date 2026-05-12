from __future__ import annotations

import argparse
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def package_phase3_artifacts(
    run_id: str,
    config_path: str | Path | None = None,
    artifacts_dir: str | Path = "artifacts",
    reports_dir: str | Path = "reports",
    outcomes_dir: str | Path = "data/outcomes",
    logs_dir: str | Path = "logs",
    results_dir: str | Path = "results/phase1",
    upload: bool = True,
) -> dict[str, Any]:
    resolved_config_path = infer_config_path(run_id, config_path)
    artifact_root = Path(artifacts_dir)
    artifact_root.mkdir(parents=True, exist_ok=True)
    zip_path = artifact_root / f"phase3b_{run_id}.zip"
    manifest_path = artifact_root / f"phase3b_{run_id}_manifest.json"

    files = _collect_files(run_id, resolved_config_path, reports_dir, outcomes_dir, logs_dir, results_dir)
    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": resolved_config_path.as_posix(),
        "zip_path": str(zip_path),
        "manifest_path": str(manifest_path),
        "files": [str(path) for path in files],
        "selected_adapter_metadata": _selected_adapter_metadata(run_id, results_dir),
        "upload": {"attempted": False, "skipped": True, "reason": "HF_TOKEN or HF_REPO_ID missing"},
    }

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.exists() and path.is_file():
                archive.write(path, path.as_posix())
        metadata_name = f"artifacts/selected_adapter_metadata_{run_id}.json"
        archive.writestr(metadata_name, json.dumps(manifest["selected_adapter_metadata"], indent=2, sort_keys=True))
        manifest["files"].append(metadata_name)

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if upload and os.environ.get("HF_TOKEN") and os.environ.get("HF_REPO_ID"):
        manifest["upload"] = _upload_to_hub(zip_path, manifest_path, manifest)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def infer_config_path(run_id: str, config_path: str | Path | None = None) -> Path:
    if config_path:
        return Path(config_path)
    normalized = run_id.lower()
    if "phase3b" in normalized:
        return Path("configs/phase3b_harder_symbolic_ranking_fast.yaml")
    if "phase3a" in normalized:
        return Path("configs/phase3a_symbolic_candidate_expansion.yaml")
    raise ValueError(
        "Could not infer --config from run_id. Pass --config explicitly, for example "
        "--config configs/phase3b_harder_symbolic_ranking_fast.yaml or "
        "--config configs/phase3a_symbolic_candidate_expansion.yaml."
    )


def _collect_files(
    run_id: str,
    config_path: str | Path,
    reports_dir: str | Path,
    outcomes_dir: str | Path,
    logs_dir: str | Path,
    results_dir: str | Path,
) -> list[Path]:
    files: list[Path] = []
    config = Path(config_path)
    if config.exists():
        files.append(config)
    for root in [Path(reports_dir), Path(outcomes_dir), Path(logs_dir)]:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if root.name == "outcomes" and "phase3b" not in path.name:
                continue
            files.append(path)
    result_path = Path(results_dir) / f"{run_id}.json"
    if result_path.exists():
        files.append(result_path)
    return sorted(dict.fromkeys(files))


def _selected_adapter_metadata(run_id: str, results_dir: str | Path) -> dict[str, Any]:
    result_path = Path(results_dir) / f"{run_id}.json"
    if not result_path.exists():
        return {"run_id": run_id, "available": False, "reason": "result json not found"}
    result = json.loads(result_path.read_text(encoding="utf-8"))
    selected_id = result.get("selected_candidate_id") or result.get("active_checkpoint_id")
    selected_eval = None
    for evaluation in result.get("candidate_evaluations", []):
        candidate = evaluation.get("candidate", {}) if isinstance(evaluation, dict) else {}
        if candidate.get("id") == selected_id or evaluation.get("selection", {}).get("selected"):
            selected_eval = evaluation
            break
    metadata = {}
    adapter_config = {}
    if isinstance(selected_eval, dict):
        candidate = selected_eval.get("candidate", {})
        if isinstance(candidate, dict):
            metadata = candidate.get("metadata", {}) if isinstance(candidate.get("metadata"), dict) else {}
            adapter_config = candidate.get("adapter_config", {}) if isinstance(candidate.get("adapter_config"), dict) else {}
    return {
        "run_id": run_id,
        "available": True,
        "selected_candidate_id": selected_id,
        "active_checkpoint_id": result.get("active_checkpoint_id"),
        "checkpoint_path": result.get("checkpoint_path"),
        "adapter_size_bytes": metadata.get("adapter_size_bytes"),
        "candidate_recipe": metadata.get("candidate_recipe"),
        "adapter_config_summary": {
            key: adapter_config.get(key)
            for key in ["model_name_or_path", "rank", "alpha", "dropout", "learning_rate", "max_steps"]
            if key in adapter_config
        },
    }


def _upload_to_hub(zip_path: Path, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        return {"attempted": True, "skipped": True, "reason": f"huggingface_hub unavailable: {exc!r}"}
    repo_id = os.environ["HF_REPO_ID"]
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    for path in [zip_path, manifest_path]:
        if path.exists():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=path.name,
                repo_id=repo_id,
                repo_type=os.environ.get("HF_REPO_TYPE", "dataset"),
            )
    return {"attempted": True, "skipped": False, "repo_id": repo_id}


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Phase 3B cloud-run artifacts.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--outcomes-dir", default="data/outcomes")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--results-dir", default="results/phase1")
    args = parser.parse_args()

    try:
        manifest = package_phase3_artifacts(
            run_id=args.run_id,
            config_path=args.config,
            artifacts_dir=args.artifacts_dir,
            reports_dir=args.reports_dir,
            outcomes_dir=args.outcomes_dir,
            logs_dir=args.logs_dir,
            results_dir=args.results_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"phase3 artifacts wrote {manifest['zip_path']}")
    if manifest["upload"].get("skipped"):
        print(f"HF upload skipped: {manifest['upload'].get('reason')}")


if __name__ == "__main__":
    main()

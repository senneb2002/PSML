from __future__ import annotations

import argparse
import os
from pathlib import Path

from package_phase3_artifacts import package_phase3_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 3B cloud env/config/artifact packaging without training.")
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID", "phase3b_cloud_smoke"))
    parser.add_argument("--run-seed", default=os.environ.get("RUN_SEED", "1"))
    parser.add_argument(
        "--config",
        default=os.environ.get(
            "CONFIG",
            os.environ.get("CONFIG_PATH", "configs/phase3b_harder_symbolic_ranking_gpu.yaml"),
        ),
    )
    parser.add_argument("--work-dir", default="test_runs/phase3b_cloud_smoke")
    args = parser.parse_args()

    config = Path(args.config)
    if not config.exists():
        raise SystemExit(f"config not found: {config}")

    print(f"RUN_ID={args.run_id}")
    print(f"RUN_SEED={args.run_seed}")
    print(f"CONFIG={config.as_posix()}")
    print(f"HF_REPO_ID_visible={bool(os.environ.get('HF_REPO_ID'))}")
    print(f"HF_TOKEN_visible={bool(os.environ.get('HF_TOKEN'))}")

    root = Path(args.work_dir)
    manifest = package_phase3_artifacts(
        run_id=args.run_id,
        config_path=config,
        artifacts_dir=root / "artifacts",
        reports_dir=root / "reports",
        outcomes_dir=root / "outcomes",
        logs_dir=root / "logs",
        results_dir=root / "results" / "phase1",
        upload=False,
    )
    print(f"smoke artifact zip={manifest['zip_path']}")
    print(f"smoke manifest={manifest['manifest_path']}")


if __name__ == "__main__":
    main()

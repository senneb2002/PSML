#!/usr/bin/env bash
set -euo pipefail

RUN_SEED="${RUN_SEED:-1}"
RUN_ID="${RUN_ID:-phase3b_cloud_${RUN_SEED}}"
CONFIG="${CONFIG:-${CONFIG_PATH:-configs/phase3b_harder_symbolic_ranking_gpu.yaml}}"
LOG_DIR="${LOG_DIR:-logs}"
REPORTS_DIR="${REPORTS_DIR:-reports}"
RESULTS_GLOB="${RESULTS_GLOB:-results/phase1/*.json}"
mkdir -p "${LOG_DIR}" "${REPORTS_DIR}" artifacts

echo "phase3b cloud run_id=${RUN_ID} seed=${RUN_SEED} config=${CONFIG}"
echo "working_directory=$(pwd)"
python --version
python -m pip install -e ".[dev,train]"

python - <<'PY'
import platform
import sys

print("python", sys.version.replace("\n", " "))
print("platform", platform.platform())
try:
    import torch
    print("torch", torch.__version__)
    print("cuda_available", torch.cuda.is_available())
    print("cuda_version", torch.version.cuda)
    print("device_count", torch.cuda.device_count())
    for index in range(torch.cuda.device_count()):
        print(f"gpu_{index}", torch.cuda.get_device_name(index))
except Exception as exc:
    print("torch_info_error", repr(exc))
PY

python -m plastic_lab.experiments.phase1_local_plasticity \
  --config "${CONFIG}" \
  --run.seed "${RUN_SEED}" \
  --run.run_id "${RUN_ID}" \
  --phase2_advisor.enabled true \
  2>&1 | tee "${LOG_DIR}/${RUN_ID}.log"

python -m plastic_lab.reports.phase3b_harder_symbolic_ranking \
  --results-glob "${RESULTS_GLOB}" \
  --out "${REPORTS_DIR}/phase3b_harder_symbolic_ranking_report.md" \
  --json-out "${REPORTS_DIR}/phase3b_harder_symbolic_ranking_report.json"

python scripts/package_phase3_artifacts.py \
  --run-id "${RUN_ID}" \
  --config "${CONFIG}" \
  --reports-dir "${REPORTS_DIR}" \
  --logs-dir "${LOG_DIR}"

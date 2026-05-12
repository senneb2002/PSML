# Cloud Phase 3B Runs

This repo can run Phase 3B candidate-ranking experiments on a remote GPU while keeping the same Phase 1 gates: every candidate is trained, evaluated old-vs-new, and accepted or rejected by the local protocol. The Phase 2 advisor only annotates and ranks candidates.

## Local Dry Run

Use the CPU fast config to check packaging and report generation before spending GPU time:

```bash
RUN_ID=phase3b_dry_run RUN_SEED=1 CONFIG=configs/phase3b_harder_symbolic_ranking_fast.yaml bash scripts/run_phase3b_cloud.sh
```

For a no-training smoke check, validate that the config exists, environment variables are visible, and artifact packaging works:

```bash
RUN_ID=phase3b_cloud_smoke RUN_SEED=1 python scripts/smoke_phase3b_cloud.py
```

Artifacts are written to:

```text
artifacts/phase3b_<run_id>.zip
artifacts/phase3b_<run_id>_manifest.json
```

## GPU Run

The cloud script installs the package with training dependencies, prints Python/Torch/CUDA/GPU info, runs the Phase 3B experiment, generates reports, and packages artifacts.

```bash
RUN_ID=phase3b_cloud_1 RUN_SEED=1 bash scripts/run_phase3b_cloud.sh
```

The default GPU config is `configs/phase3b_harder_symbolic_ranking_gpu.yaml`. It uses `device: cuda`, `local_files_only: false`, and six Phase 3B candidate recipes.

Useful environment variables:

```bash
RUN_ID=phase3b_cloud_1
RUN_SEED=1
CONFIG=configs/phase3b_harder_symbolic_ranking_gpu.yaml
REPORTS_DIR=reports
LOG_DIR=logs
HF_TOKEN=
HF_REPO_ID=
```

If `HF_TOKEN` and `HF_REPO_ID` are set, `scripts/package_phase3_artifacts.py` uploads the zip and manifest to the Hub. If they are missing, upload is skipped cleanly and the local artifact paths are printed.

## Hugging Face Jobs Example

One seed:

```bash
hf jobs run --flavor gpu-t4-small \
  --env RUN_ID=phase3b_cloud_1 \
  --env RUN_SEED=1 \
  --env HF_REPO_ID=your-user-or-org/psml-phase3-artifacts \
  --secret HF_TOKEN \
  -- bash scripts/run_phase3b_cloud.sh
```

Three seeds:

```bash
for seed in 1 2 3; do
  hf jobs run --flavor gpu-t4-small \
    --env RUN_ID=phase3b_cloud_${seed} \
    --env RUN_SEED=${seed} \
    --env HF_REPO_ID=your-user-or-org/psml-phase3-artifacts \
    --secret HF_TOKEN \
    -- bash scripts/run_phase3b_cloud.sh
done
```

## Retrieving Artifacts

Without Hub upload, retrieve the local files from the runner workspace:

```text
artifacts/phase3b_<run_id>.zip
artifacts/phase3b_<run_id>_manifest.json
```

With Hub upload, download the same files from the configured `HF_REPO_ID`. The zip contains reports, Phase 3B outcome files, the config used, logs when present, the run result JSON, and selected adapter metadata. It does not include full adapter checkpoints by default.

## Windows PowerShell Launch

From Windows PowerShell, set the run variables and call the Hugging Face CLI. If `hf` is not on `PATH`, use the installed `hf.exe` path under your Python scripts directory.

```powershell
$env:RUN_ID = "phase3b_cloud_1"
$env:RUN_SEED = "1"
$env:HF_REPO_ID = "your-user-or-org/psml-phase3-artifacts"
```

If you are already logged in locally, you can forward the token from the local CLI:

```powershell
$env:HF_TOKEN = (& "$env:APPDATA\Python\Python314\Scripts\hf.exe" auth token)
```

No-training smoke check:

```powershell
python scripts/smoke_phase3b_cloud.py
```

Launch one seed:

```powershell
& "$env:APPDATA\Python\Python314\Scripts\hf.exe" jobs run `
  --flavor gpu-t4-small `
  --env RUN_ID=$env:RUN_ID `
  --env RUN_SEED=$env:RUN_SEED `
  --env CONFIG=configs/phase3b_harder_symbolic_ranking_gpu.yaml `
  --env HF_REPO_ID=$env:HF_REPO_ID `
  --secret HF_TOKEN `
  -- bash scripts/run_phase3b_cloud.sh
```

Launch three seeds:

```powershell
foreach ($seed in 1,2,3) {
  & "$env:APPDATA\Python\Python314\Scripts\hf.exe" jobs run `
    --flavor gpu-t4-small `
    --env RUN_ID="phase3b_cloud_$seed" `
    --env RUN_SEED="$seed" `
    --env CONFIG=configs/phase3b_harder_symbolic_ranking_gpu.yaml `
    --env HF_REPO_ID=$env:HF_REPO_ID `
    --secret HF_TOKEN `
    -- bash scripts/run_phase3b_cloud.sh
}
```

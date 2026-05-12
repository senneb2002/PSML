from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from plastic_lab.phase2.dataset import Outcome, load_outcomes
from plastic_lab.phase2.predictor import PREDICTOR_TARGETS, build_predictor


@dataclass(frozen=True)
class Phase2Advisor:
    predictors: dict[str, Any]
    snapshot: dict[str, Any]
    enabled: bool = True

    def predict(self, row: Outcome) -> dict[str, Any]:
        if not self.enabled:
            return {}
        timestamp = datetime.now(timezone.utc).isoformat()
        predictions: dict[str, Any] = {
            "predictor_name": "+".join(
                sorted({getattr(predictor, "name", "unknown") for predictor in self.predictors.values()})
            )
            or "none",
            "predictor_training_snapshot": self.snapshot,
            "prediction_timestamp": timestamp,
        }
        for target, predictor in self.predictors.items():
            probability = predictor.predict_proba([row])[0]
            prediction = predictor.predict([row])[0]
            predictions[f"predicted_{target}"] = bool(prediction)
            predictions[f"predicted_{target}_probability"] = probability
        return predictions


def build_phase2_advisor(config: dict[str, Any], default_outcomes_path: str | Path) -> Phase2Advisor | None:
    if not bool(config.get("enabled", False)):
        return None
    targets = [str(item) for item in config.get("targets", sorted(PREDICTOR_TARGETS))]
    unsupported = sorted(set(targets).difference(PREDICTOR_TARGETS))
    if unsupported:
        raise ValueError(f"Unsupported phase2 advisor targets: {unsupported}")
    path = Path(str(config.get("predictor_path") or default_outcomes_path))
    if not path.exists():
        return Phase2Advisor(
            predictors={},
            snapshot={
                "path": str(path),
                "row_count": 0,
                "available": False,
                "reason": "outcome snapshot not found",
            },
            enabled=False,
        )
    rows = load_outcomes(path)
    predictors = {target: build_predictor(rows, target) for target in targets if rows}
    return Phase2Advisor(
        predictors=predictors,
        snapshot={
            "path": str(path),
            "row_count": len(rows),
            "available": True,
            "targets": targets,
        },
    )


def advisory_actual_fields(row: Outcome) -> dict[str, Any]:
    actual_regress = float(row.get("regression_delta") or 0.0) < 0.0 or bool(
        row.get("broken_regression_task_ids")
    )
    actual_accepted = bool(row.get("eligible", False))
    actual_selected = bool(row.get("selected", False))
    actuals = {
        "actual_will_regress": actual_regress,
        "actual_will_be_accepted": actual_accepted,
        "actual_will_be_selected": actual_selected,
    }
    errors: list[float] = []
    for target, actual in [
        ("will_regress", actual_regress),
        ("will_be_accepted", actual_accepted),
        ("will_be_selected", actual_selected),
    ]:
        predicted_key = f"predicted_{target}"
        probability_key = f"predicted_{target}_probability"
        if predicted_key in row:
            actuals[f"prediction_correct_{target}"] = bool(row[predicted_key]) == actual
        if row.get(probability_key) is not None:
            error = abs(float(row[probability_key]) - (1.0 if actual else 0.0))
            actuals[f"calibration_error_{target}"] = error
            errors.append(error)
    if errors:
        actuals["calibration_error"] = sum(errors) / len(errors)
    return actuals

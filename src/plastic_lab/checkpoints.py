from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from plastic_lab.adapters import FakeAdapter

CheckpointStatus = Literal["accepted", "rejected", "pending"]


@dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    adapter_path: str
    parent_id: str | None
    status: CheckpointStatus
    eval_result_path: str | None
    timestamp: str


@dataclass(frozen=True)
class CheckpointLedger:
    path: Path
    active_pointer_path: Path
    active_checkpoint_id: str | None
    records: list[CheckpointRecord]


def save_adapter_checkpoint(adapter: FakeAdapter, path: str | Path) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(
            {
                "adapter_type": "FakeAdapter",
                "offset": adapter.offset,
                "replay_overrides": adapter.replay_overrides,
                "task_overrides": adapter.task_overrides,
                "rules": adapter.rules,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return checkpoint_path


def load_adapter_checkpoint(path: str | Path) -> FakeAdapter:
    checkpoint_path = Path(path)
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "adapter.json"
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if payload.get("adapter_type") != "FakeAdapter":
        raise ValueError(f"Unsupported adapter checkpoint: {path}")
    return FakeAdapter(
        offset=int(payload["offset"]),
        replay_overrides=dict(payload.get("replay_overrides", {})),
        task_overrides=dict(payload.get("task_overrides", {})),
        rules=list(payload.get("rules", [])),
    )


def load_ledger(path: str | Path, active_pointer_path: str | Path | None = None) -> CheckpointLedger:
    ledger_path = Path(path)
    pointer_path = Path(active_pointer_path) if active_pointer_path else ledger_path.parent / "ACTIVE.json"
    if not ledger_path.exists():
        return CheckpointLedger(
            path=ledger_path,
            active_pointer_path=pointer_path,
            active_checkpoint_id=None,
            records=[],
        )
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    records = [CheckpointRecord(**record) for record in payload.get("records", [])]
    return CheckpointLedger(
        path=ledger_path,
        active_pointer_path=pointer_path,
        active_checkpoint_id=payload.get("active_checkpoint_id"),
        records=records,
    )


def save_ledger(ledger: CheckpointLedger) -> CheckpointLedger:
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active_checkpoint_id": ledger.active_checkpoint_id,
        "active_pointer_path": str(ledger.active_pointer_path),
        "records": [asdict(record) for record in ledger.records],
    }
    ledger.path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if ledger.active_checkpoint_id:
        ledger.active_pointer_path.write_text(
            json.dumps({"active_checkpoint_id": ledger.active_checkpoint_id}, indent=2) + "\n",
            encoding="utf-8",
        )
    return ledger


def ensure_initial_checkpoint(
    checkpoint_dir: str | Path,
    checkpoint_id: str,
    adapter: FakeAdapter | None = None,
) -> CheckpointLedger:
    root = Path(checkpoint_dir)
    ledger = load_ledger(root / "ledger.json", root / "ACTIVE.json")
    if get_record(ledger, checkpoint_id):
        return ledger

    adapter_path = root / checkpoint_id / "adapter.json"
    save_adapter_checkpoint(adapter or FakeAdapter(), adapter_path)
    record = CheckpointRecord(
        checkpoint_id=checkpoint_id,
        adapter_path=str(adapter_path),
        parent_id=None,
        status="accepted",
        eval_result_path=None,
        timestamp=_timestamp(),
    )
    ledger = CheckpointLedger(
        path=ledger.path,
        active_pointer_path=ledger.active_pointer_path,
        active_checkpoint_id=checkpoint_id,
        records=[*ledger.records, record],
    )
    return save_ledger(ledger)


def record_candidate_checkpoint(
    ledger: CheckpointLedger,
    checkpoint_id: str,
    adapter_path: str | Path,
    parent_id: str,
    status: CheckpointStatus,
    eval_result_path: str | Path | None,
    make_active: bool,
) -> CheckpointLedger:
    record = CheckpointRecord(
        checkpoint_id=checkpoint_id,
        adapter_path=str(adapter_path),
        parent_id=parent_id,
        status=status,
        eval_result_path=str(eval_result_path) if eval_result_path else None,
        timestamp=_timestamp(),
    )
    next_records = [existing for existing in ledger.records if existing.checkpoint_id != checkpoint_id]
    next_records.append(record)
    return save_ledger(
        CheckpointLedger(
            path=ledger.path,
            active_pointer_path=ledger.active_pointer_path,
            active_checkpoint_id=checkpoint_id if make_active else ledger.active_checkpoint_id,
            records=next_records,
        )
    )


def update_checkpoint_status(
    ledger: CheckpointLedger,
    checkpoint_id: str,
    status: CheckpointStatus,
    eval_result_path: str | Path | None,
    make_active: bool,
) -> CheckpointLedger:
    records: list[CheckpointRecord] = []
    for record in ledger.records:
        if record.checkpoint_id == checkpoint_id:
            records.append(
                CheckpointRecord(
                    checkpoint_id=record.checkpoint_id,
                    adapter_path=record.adapter_path,
                    parent_id=record.parent_id,
                    status=status,
                    eval_result_path=str(eval_result_path) if eval_result_path else record.eval_result_path,
                    timestamp=_timestamp(),
                )
            )
        else:
            records.append(record)
    return save_ledger(
        CheckpointLedger(
            path=ledger.path,
            active_pointer_path=ledger.active_pointer_path,
            active_checkpoint_id=checkpoint_id if make_active else ledger.active_checkpoint_id,
            records=records,
        )
    )


def get_active_record(ledger: CheckpointLedger) -> CheckpointRecord:
    if ledger.active_checkpoint_id is None:
        raise ValueError("No active checkpoint")
    record = get_record(ledger, ledger.active_checkpoint_id)
    if record is None:
        raise ValueError(f"Active checkpoint missing from ledger: {ledger.active_checkpoint_id}")
    return record


def get_record(ledger: CheckpointLedger, checkpoint_id: str) -> CheckpointRecord | None:
    return next((record for record in ledger.records if record.checkpoint_id == checkpoint_id), None)


def load_active_adapter(ledger: CheckpointLedger) -> FakeAdapter:
    return load_adapter_checkpoint(get_active_record(ledger).adapter_path)


def latest_accepted_checkpoint(ledger: CheckpointLedger) -> CheckpointRecord:
    accepted = [record for record in ledger.records if record.status == "accepted"]
    if not accepted:
        raise ValueError("No accepted checkpoint available")
    return accepted[-1]


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()

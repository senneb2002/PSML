from __future__ import annotations

from plastic_lab.checkpoints import (
    CheckpointLedger,
    CheckpointRecord,
    save_ledger,
    update_checkpoint_status,
)


def reject_and_rollback(
    ledger: CheckpointLedger,
    rejected_checkpoint_id: str,
    previous_checkpoint_id: str,
    eval_result_path: str,
) -> CheckpointLedger:
    ledger = update_checkpoint_status(
        ledger=ledger,
        checkpoint_id=rejected_checkpoint_id,
        status="rejected",
        eval_result_path=eval_result_path,
        make_active=False,
    )
    return set_active_checkpoint(ledger, previous_checkpoint_id)


def set_active_checkpoint(ledger: CheckpointLedger, checkpoint_id: str) -> CheckpointLedger:
    if not any(record.checkpoint_id == checkpoint_id for record in ledger.records):
        raise ValueError(f"Cannot activate unknown checkpoint: {checkpoint_id}")
    return save_ledger(
        CheckpointLedger(
            path=ledger.path,
            active_pointer_path=ledger.active_pointer_path,
            active_checkpoint_id=checkpoint_id,
            records=ledger.records,
        )
    )


def previous_accepted_checkpoint(
    ledger: CheckpointLedger,
    parent_checkpoint_id: str,
) -> CheckpointRecord:
    for record in reversed(ledger.records):
        if record.checkpoint_id == parent_checkpoint_id and record.status == "accepted":
            return record
    raise ValueError(f"No accepted rollback target found for {parent_checkpoint_id}")

from __future__ import annotations

import uuid
from pathlib import Path

from plastic_lab.adapters import FakeAdapter
from plastic_lab.checkpoints import (
    ensure_initial_checkpoint,
    get_active_record,
    load_ledger,
    record_candidate_checkpoint,
    save_adapter_checkpoint,
    update_checkpoint_status,
)
from plastic_lab.rollback import reject_and_rollback


def test_accepted_candidate_becomes_active() -> None:
    root = _workspace_root()
    ledger = ensure_initial_checkpoint(root, "base")
    candidate_path = root / "adapters" / "candidate.json"
    save_adapter_checkpoint(FakeAdapter(offset=1), candidate_path)
    ledger = record_candidate_checkpoint(ledger, "candidate", candidate_path, "base", "pending", None, False)

    ledger = update_checkpoint_status(ledger, "candidate", "accepted", "eval.json", make_active=True)

    assert get_active_record(ledger).checkpoint_id == "candidate"


def test_rejected_candidate_does_not_become_active() -> None:
    root = _workspace_root()
    ledger = ensure_initial_checkpoint(root, "base")
    candidate_path = root / "adapters" / "candidate.json"
    save_adapter_checkpoint(FakeAdapter(offset=1), candidate_path)

    ledger = record_candidate_checkpoint(ledger, "candidate", candidate_path, "base", "rejected", "eval.json", False)

    assert get_active_record(ledger).checkpoint_id == "base"


def test_rollback_restores_previous_accepted_checkpoint() -> None:
    root = _workspace_root()
    ledger = ensure_initial_checkpoint(root, "base")
    candidate_path = root / "adapters" / "candidate.json"
    save_adapter_checkpoint(FakeAdapter(offset=1), candidate_path)
    ledger = record_candidate_checkpoint(ledger, "candidate", candidate_path, "base", "pending", None, True)
    assert get_active_record(ledger).checkpoint_id == "candidate"

    ledger = reject_and_rollback(ledger, "candidate", "base", "eval.json")

    reloaded = load_ledger(root / "ledger.json", root / "ACTIVE.json")
    assert get_active_record(ledger).checkpoint_id == "base"
    assert get_active_record(reloaded).checkpoint_id == "base"


def _workspace_root() -> Path:
    root = Path("test_runs") / uuid.uuid4().hex / "checkpoints"
    root.mkdir(parents=True)
    return root

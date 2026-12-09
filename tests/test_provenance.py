import json
import multiprocessing
import os
from pathlib import Path

import pytest

from src.provenance import AUDIT_HEAD_NAME, AuditIntegrityError, AuditStore
from src.runtime import sha256_bytes


def append_audit_event(directory: str, index: int) -> None:
    AuditStore(Path(directory)).append({"event_type": "concurrent", "index": index})


def test_audit_records_are_hash_chained(tmp_path: Path) -> None:
    store = AuditStore(tmp_path)
    first = store.append({"event_type": "first"})
    second = store.append({"event_type": "second"})
    assert first.sequence == 1
    assert second.sequence == 2
    assert first.previous_record_sha256 is None
    assert second.previous_record_sha256 == first.record_sha256
    assert store.verify_chain() == second.record_sha256


def test_audit_tampering_is_detected(tmp_path: Path) -> None:
    store = AuditStore(tmp_path)
    store.append({"event_type": "first"})
    record = next(tmp_path.glob("*.json"))
    payload = json.loads(record.read_text())
    payload["event"]["event_type"] = "altered"
    record.write_text(json.dumps(payload))
    with pytest.raises(AuditIntegrityError, match="digest mismatch"):
        store.verify_chain()


def test_audit_tail_truncation_is_detected_by_persisted_head(tmp_path: Path) -> None:
    store = AuditStore(tmp_path)
    store.append({"event_type": "first"})
    second = store.append({"event_type": "second"})
    record = next(tmp_path.glob(f"*_{second.record_sha256}.json"))
    record.unlink()

    with pytest.raises(AuditIntegrityError, match="head does not match"):
        store.verify_chain()


def test_audit_sequence_does_not_depend_on_wall_clock(tmp_path: Path) -> None:
    store = AuditStore(tmp_path)
    for index in range(3):
        store.append({"event_type": "ordered", "index": index})

    assert [path.name.split("_", maxsplit=1)[0] for path in sorted(tmp_path.glob("*.json"))] == [
        "00000000000000000001",
        "00000000000000000002",
        "00000000000000000003",
    ]


def test_audit_appends_are_serialized_across_processes(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=append_audit_event, args=(str(tmp_path), index))
        for index in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0

    store = AuditStore(tmp_path)
    assert store.verify_chain() is not None
    assert len(list(tmp_path.glob("*.json"))) == 4


def test_audit_check_accessible_avoids_rehash_and_probe_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AuditStore(tmp_path)
    store.append({"event_type": "first"})
    second = store.append({"event_type": "second"})

    def unexpected_call() -> None:
        raise AssertionError("check_accessible must stay O(1) without rehashing or probing")

    monkeypatch.setattr(store, "_verify_chain_unlocked", unexpected_call)
    monkeypatch.setattr(store, "_probe_writable", unexpected_call)
    assert store.check_accessible() == second.record_sha256

    with pytest.raises(AuditIntegrityError, match="does not exist"):
        AuditStore(tmp_path / "missing").check_accessible()

    if os.geteuid() != 0:
        readonly_dir = tmp_path / "readonly"
        readonly_dir.mkdir()
        readonly_dir.chmod(0o500)
        try:
            with pytest.raises(PermissionError, match="not writable"):
                AuditStore(readonly_dir).check_accessible()
        finally:
            readonly_dir.chmod(0o700)

    (tmp_path / AUDIT_HEAD_NAME).write_text("[]", encoding="utf-8")
    with pytest.raises(AuditIntegrityError, match="invalid schema"):
        store.check_accessible()


def test_audit_rejects_nondict_json_and_middle_deletion(tmp_path: Path) -> None:
    chain_dir = tmp_path / "middle"
    store = AuditStore(chain_dir)
    store.append({"event_type": "one"})
    second = store.append({"event_type": "two"})
    store.append({"event_type": "three"})
    next(chain_dir.glob(f"*_{second.record_sha256}.json")).unlink()
    with pytest.raises(AuditIntegrityError, match="sequence is invalid"):
        store.verify_chain()

    nondict_dir = tmp_path / "nondict"
    nondict_store = AuditStore(nondict_dir)
    first = nondict_store.append({"event_type": "one"})
    next(nondict_dir.glob(f"*_{first.record_sha256}.json")).unlink()
    encoded = b"[]"
    digest = sha256_bytes(encoded)
    (nondict_dir / f"00000000000000000001_{digest}.json").write_bytes(encoded)
    with pytest.raises(AuditIntegrityError, match="schema is invalid"):
        nondict_store.verify_chain()

    (nondict_dir / AUDIT_HEAD_NAME).write_text(
        json.dumps({"schema_version": True, "sequence": 1, "record_sha256": digest}),
        encoding="utf-8",
    )
    with pytest.raises(AuditIntegrityError, match="invalid schema"):
        nondict_store.check_accessible()

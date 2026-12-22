from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from agent import orchestrator as orchestrator_mod


class _RaisingHistoryReader:
    def get_vehicle_history(self, vehicle_id: str, limit: int = 5) -> dict[str, Any]:
        raise RuntimeError(f"boom:{vehicle_id}:{limit}")


def test_load_vehicle_memory_safe_logs_warning_on_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dummy = SimpleNamespace(
        settings=SimpleNamespace(dm_tool_timeout_seconds=0.5),
        history_reader=_RaisingHistoryReader(),
    )

    with caplog.at_level(logging.WARNING, logger=orchestrator_mod.__name__):
        result = orchestrator_mod.DiagnosticOrchestrator._load_vehicle_memory_safe(
            dummy,
            "  veh-42  ",
            limit=3,
        )

    assert result is None
    assert any(
        record.levelno == logging.WARNING
        and "preload_vehicle_memory failed" in record.getMessage()
        and "veh-42" in record.getMessage()
        and "RuntimeError" in record.getMessage()
        for record in caplog.records
    )


def test_load_vehicle_memory_safe_skips_blank_vehicle_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dummy = SimpleNamespace(
        settings=SimpleNamespace(dm_tool_timeout_seconds=0.5),
        history_reader=_RaisingHistoryReader(),
    )

    with caplog.at_level(logging.WARNING, logger=orchestrator_mod.__name__):
        result = orchestrator_mod.DiagnosticOrchestrator._load_vehicle_memory_safe(
            dummy,
            "   ",
        )

    assert result is None
    assert caplog.records == []


def test_bounded_session_lock_map_rejects_invalid_capacity() -> None:
    with pytest.raises(ValueError, match="max_entries"):
        orchestrator_mod.BoundedSessionLockMap(max_entries=0)


def test_bounded_session_lock_map_evicts_oldest_idle_locks() -> None:
    lock_map = orchestrator_mod.BoundedSessionLockMap(max_entries=2)

    lock_a = lock_map.get("chat-a")
    lock_b = lock_map.get("chat-b")
    assert lock_map.get("chat-a") is lock_a

    lock_c = lock_map.get("chat-c")
    assert len(lock_map) == 2
    assert lock_map.get("chat-a") is lock_a
    assert lock_map.get("chat-c") is lock_c
    assert lock_map.get("chat-b") is not lock_b


def test_bounded_session_lock_map_does_not_evict_active_lock() -> None:
    lock_map = orchestrator_mod.BoundedSessionLockMap(max_entries=1)

    with lock_map.acquire("chat-active") as active_lock:
        with lock_map.acquire("chat-active") as nested_lock:
            assert nested_lock is active_lock
        _ = lock_map.get("chat-other")
        assert len(lock_map) == 2

    assert len(lock_map) == 1


def test_bounded_session_lock_map_does_not_evict_lock_held_by_other_thread() -> None:
    lock_map = orchestrator_mod.BoundedSessionLockMap(max_entries=1)
    acquired = threading.Event()
    release = threading.Event()
    holder_lock: list[threading.RLock] = []

    def worker() -> None:
        lock = lock_map.get("chat-worker")
        holder_lock.append(lock)
        with lock:
            acquired.set()
            release.wait(timeout=2.0)

    thread = threading.Thread(target=worker)
    thread.start()
    assert acquired.wait(timeout=2.0)

    try:
        _ = lock_map.get("chat-new")
        assert len(lock_map) == 2
        assert lock_map.get("chat-worker") is holder_lock[0]
    finally:
        release.set()
        thread.join(timeout=2.0)


def test_canonical_tool_signature_is_deterministic() -> None:
    sig_fn = orchestrator_mod.DiagnosticOrchestrator._canonical_tool_signature

    sig_1 = sig_fn("search_dtc", {"b": 2, "a": 1})
    sig_2 = sig_fn("search_dtc", {"a": 1, "b": 2})
    assert sig_1 == sig_2

    class _CustomObj:
        def __str__(self) -> str:
            return "custom-value"

    sig_3 = sig_fn("search_dtc", {"z": _CustomObj(), "a": [1, 2]})
    sig_4 = sig_fn("search_dtc", {"a": [1, 2], "z": _CustomObj()})
    assert sig_3 == sig_4

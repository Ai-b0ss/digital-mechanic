from __future__ import annotations

import threading
from typing import Any

import pytest

from backend import api as backend_api
from backend import support_events


def _make_chat_lock_owner() -> Any:
    """Instantiate the backend.api class defining get_chat_lock without running __init__."""
    for obj in vars(backend_api).values():
        if isinstance(obj, type) and callable(getattr(obj, "get_chat_lock", None)):
            owner = object.__new__(obj)
            owner._chat_locks_guard = threading.Lock()
            owner._chat_locks = {}
            return owner
    raise AssertionError("No class defining get_chat_lock found in backend.api")


def test_get_chat_lock_evicts_unlocked_entries_at_limit() -> None:
    owner = _make_chat_lock_owner()

    for idx in range(1024):
        owner.get_chat_lock(f"chat-{idx}")

    assert len(owner._chat_locks) == 1024

    new_lock = owner.get_chat_lock("chat-new")
    assert isinstance(new_lock, type(threading.Lock()))
    assert "chat-new" in owner._chat_locks
    assert len(owner._chat_locks) == 1


def test_get_chat_lock_preserves_locked_entries_during_eviction() -> None:
    owner = _make_chat_lock_owner()

    active_lock = owner.get_chat_lock("chat-active")
    assert active_lock.acquire(blocking=False)
    try:
        for idx in range(1023):
            owner.get_chat_lock(f"chat-{idx}")

        assert len(owner._chat_locks) == 1024

        new_lock = owner.get_chat_lock("chat-overflow")
        assert len(owner._chat_locks) == 2
        assert owner._chat_locks["chat-active"] is active_lock
        assert owner._chat_locks["chat-overflow"] is new_lock
    finally:
        active_lock.release()


def test_get_chat_lock_reuses_existing_lock_without_eviction() -> None:
    owner = _make_chat_lock_owner()

    locks = [owner.get_chat_lock(f"chat-{idx}") for idx in range(1024)]
    assert owner.get_chat_lock("chat-0") is locks[0]
    assert len(owner._chat_locks) == 1024


def test_dropped_support_events_counter_and_safe_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    support_events.reset_dropped_support_events_count()
    assert support_events.get_dropped_support_events_count() == 0

    def _boom(_message: object, *_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logger failure")

    monkeypatch.setattr(support_events.support_logger, "warning", _boom)

    sink: list[dict[str, Any]] = []
    secret_marker = "SUPER_SECRET_MANUAL_CONTENT_12345"
    record = support_events.emit_support_escalation_event(
        correlation_id="corr-audit-1",
        route="/api/chat",
        chat_id="chat-audit-1",
        context_version=1,
        anomaly_type=secret_marker,
        sink=sink,
    )

    assert record is not None
    assert len(sink) == 1
    assert support_events.get_dropped_support_events_count() == 1

    captured = capsys.readouterr()
    assert "dropped event #1" in captured.err
    assert "RuntimeError" in captured.err
    assert secret_marker not in captured.err

    support_events.reset_dropped_support_events_count()
    assert support_events.get_dropped_support_events_count() == 0

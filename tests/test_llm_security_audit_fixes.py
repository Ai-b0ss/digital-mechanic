from __future__ import annotations

import logging
import threading
from collections.abc import Iterator

import pytest

from agent.llm_provider import LLMSchemaError, strip_closed_think_blocks
from agent.tools import (
    ToolCancelledError,
    ToolTimeoutError,
    execute_tool_with_deadline,
    get_orphan_tool_thread_count,
    reset_orphan_tool_thread_count,
)


class _OuterDeadlineEvent(threading.Event):
    def __init__(self) -> None:
        super().__init__()
        self.timed_out = False


@pytest.fixture(autouse=True)
def _reset_orphan_counter() -> Iterator[None]:
    reset_orphan_tool_thread_count()
    yield
    reset_orphan_tool_thread_count()


def test_execute_tool_with_deadline_does_not_count_completed_worker() -> None:
    result = execute_tool_with_deadline(
        lambda _cancel: "ok",
        timeout_s=1.0,
        cancel_event=threading.Event(),
        tool_name="fast_tool",
    )
    assert result == "ok"
    assert get_orphan_tool_thread_count() == 0


def test_execute_tool_with_deadline_tracks_orphan_on_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = threading.Event()
    release = threading.Event()

    def _blocking_tool(_cancel: threading.Event) -> str:
        started.set()
        release.wait(timeout=2.0)
        return "late"

    try:
        with caplog.at_level(logging.WARNING, logger="agent.tools"):
            with pytest.raises(ToolTimeoutError):
                execute_tool_with_deadline(
                    _blocking_tool,
                    timeout_s=0.05,
                    cancel_event=threading.Event(),
                    tool_name="slow_tool",
                )
        assert started.is_set()
        assert get_orphan_tool_thread_count() == 1
        assert any(
            "slow_tool" in rec.message and "timeout" in rec.message and "orphan_count=1" in rec.message
            for rec in caplog.records
        )
    finally:
        release.set()


def test_execute_tool_with_deadline_tracks_orphan_on_cancel(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = threading.Event()
    release = threading.Event()
    cancel_event = threading.Event()

    def _blocking_tool(_cancel: threading.Event) -> str:
        started.set()
        release.wait(timeout=2.0)
        return "late"

    def _trigger_cancel() -> None:
        started.wait(timeout=1.0)
        cancel_event.set()

    canceller = threading.Thread(target=_trigger_cancel, daemon=True)
    canceller.start()
    try:
        with caplog.at_level(logging.WARNING, logger="agent.tools"):
            with pytest.raises(ToolCancelledError):
                execute_tool_with_deadline(
                    _blocking_tool,
                    timeout_s=1.0,
                    cancel_event=cancel_event,
                    tool_name="cancel_tool",
                )
        assert get_orphan_tool_thread_count() == 1
        assert any(
            "cancel_tool" in rec.message and "cancelled" in rec.message and "orphan_count=1" in rec.message
            for rec in caplog.records
        )
    finally:
        release.set()
        canceller.join(timeout=1.0)


def test_execute_tool_with_deadline_tracks_orphan_on_outer_deadline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = threading.Event()
    release = threading.Event()
    cancel_event = _OuterDeadlineEvent()

    def _blocking_tool(_cancel: threading.Event) -> str:
        started.set()
        release.wait(timeout=2.0)
        return "late"

    def _trigger_outer_deadline() -> None:
        started.wait(timeout=1.0)
        cancel_event.timed_out = True
        cancel_event.set()

    trigger = threading.Thread(target=_trigger_outer_deadline, daemon=True)
    trigger.start()
    try:
        with caplog.at_level(logging.WARNING, logger="agent.tools"):
            with pytest.raises(ToolTimeoutError):
                execute_tool_with_deadline(
                    _blocking_tool,
                    timeout_s=1.0,
                    cancel_event=cancel_event,
                    tool_name="outer_deadline_tool",
                )
        assert get_orphan_tool_thread_count() == 1
        assert any(
            "outer_deadline_tool" in rec.message
            and "outer_deadline" in rec.message
            and "orphan_count=1" in rec.message
            for rec in caplog.records
        )
    finally:
        release.set()
        trigger.join(timeout=1.0)


@pytest.mark.parametrize(
    "raw",
    [
        "<think>unclosed internal reasoning",
        "prefix <think>unclosed secret reasoning",
        "<THINK>case-insensitive unclosed reasoning",
    ],
)
def test_strip_closed_think_blocks_fails_closed_on_unclosed_think(raw: str) -> None:
    with pytest.raises(LLMSchemaError):
        strip_closed_think_blocks(raw)

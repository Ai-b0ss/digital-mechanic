from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import pytest

from rag.table_extractor import (
    extract_page_tables,
    get_table_extraction_error_count,
    reset_table_extraction_error_count,
)


class _BrokenLatticePage:
    """Stub page whose lattice table extractor always fails."""

    def __init__(self) -> None:
        self.lines: list[dict[str, float]] = [{"x0": 0.0, "x1": 10.0}]
        self.rects: list[dict[str, float]] = []
        self.width: float = 595.0
        self.height: float = 842.0

    def extract_tables(self) -> list[Any]:
        raise RuntimeError("boom in extract_tables")

    def extract_words(self, **kwargs: Any) -> list[dict[str, Any]]:
        return []


class _BrokenWordsPage:
    """Stub page whose tier-2 word extractor always fails."""

    def __init__(self) -> None:
        self.lines: list[dict[str, float]] = []
        self.rects: list[dict[str, float]] = []
        self.width: float = 595.0
        self.height: float = 842.0

    def extract_tables(self) -> list[Any]:
        return []

    def extract_words(self, **kwargs: Any) -> list[dict[str, Any]]:
        raise ValueError("boom in extract_words")


@pytest.fixture(autouse=True)
def _clean_error_counter() -> Iterator[None]:
    reset_table_extraction_error_count()
    yield
    reset_table_extraction_error_count()


def test_extract_tables_failure_logs_and_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    errors: list[str] = []
    with caplog.at_level(logging.WARNING, logger="rag.table_extractor"):
        result = extract_page_tables(_BrokenLatticePage(), errors=errors)

    assert result == []
    assert get_table_extraction_error_count() == 1
    assert errors == ["extract_tables: RuntimeError"]
    assert any(
        "table_extractor extract_tables failed: RuntimeError" in rec.message
        for rec in caplog.records
    )


def test_extract_words_failure_logs_and_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    errors: list[str] = []
    with caplog.at_level(logging.WARNING, logger="rag.table_extractor"):
        result = extract_page_tables(_BrokenWordsPage(), errors=errors)

    assert result == []
    assert get_table_extraction_error_count() == 1
    assert errors == ["extract_words: ValueError"]
    assert any(
        "table_extractor extract_words failed: ValueError" in rec.message
        for rec in caplog.records
    )


def test_error_count_accumulates_and_resets_without_errors_list(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="rag.table_extractor"):
        assert extract_page_tables(_BrokenLatticePage()) == []
        assert extract_page_tables(_BrokenWordsPage()) == []

    assert get_table_extraction_error_count() == 2
    reset_table_extraction_error_count()
    assert get_table_extraction_error_count() == 0

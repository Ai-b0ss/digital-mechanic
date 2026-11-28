"""RAG package public runtime exports (zero forward imports into agent, backend, or economics)."""

from __future__ import annotations

from rag.index_store import IndexIntegrityError, IndexStore, compute_chunks_content_sha256
from rag.manual_registry import (
    DEFAULT_MANUAL_REGISTRY,
    NOT_COVERED_IN_MANUAL_PAIRS,
    PHYSICALLY_IMPOSSIBLE_PAIRS,
    ManualRegistry,
    get_capability_status,
    get_documents_for_engine,
    get_engine_group,
    get_manual_record,
    normalize_engine_model,
)
from rag.retriever import BM25ManualRetriever
from rag.text_norm import is_garbled_table_text, is_toc_chunk
from rag.verifier import (
    AtomicClaimVerdict,
    GroundingVerifier,
    classify_grounded_item_kind,
    has_executable_procedural_action,
)

__all__ = [
    "AtomicClaimVerdict",
    "BM25ManualRetriever",
    "DEFAULT_MANUAL_REGISTRY",
    "GroundingVerifier",
    "IndexIntegrityError",
    "IndexStore",
    "ManualRegistry",
    "NOT_COVERED_IN_MANUAL_PAIRS",
    "PHYSICALLY_IMPOSSIBLE_PAIRS",
    "classify_grounded_item_kind",
    "compute_chunks_content_sha256",
    "get_capability_status",
    "get_documents_for_engine",
    "get_engine_group",
    "get_manual_record",
    "has_executable_procedural_action",
    "is_garbled_table_text",
    "is_toc_chunk",
    "normalize_engine_model",
]

"""Leaf engine capability and official manual registry implementing EngineCapabilityPort."""

from __future__ import annotations

import re
from collections.abc import Sequence

from contracts.models import OFFICIAL_FAULT_TYPES, OFFICIAL_MANUALS, CapabilityStatus, EngineGroup, ManualRecord
from contracts.ports import EngineCapabilityPort

_VALID_FAULT_CODES: frozenset[str] = frozenset(ft.code for ft in OFFICIAL_FAULT_TYPES)

PHYSICALLY_IMPOSSIBLE_PAIRS: frozenset[tuple[EngineGroup, str]] = frozenset(
    {
        ("G1", "F09"),
        ("G1", "F11"),
        ("G1", "F12"),
        ("G1", "F13"),
        ("G1", "F14"),
        ("G2", "F12"),
        ("G2", "F13"),
        ("G2", "F14"),
        ("G3", "F08"),
        ("G3", "F09"),
        ("G3", "F14"),  # ЗМЗ-5234.10 uses gear-driven OHV camshaft (шестерня распредвала), no timing chain/tensioner.
        ("G4", "F08"),
        ("G4", "F09"),
        ("G4", "F11"),
    }
)

NOT_COVERED_IN_MANUAL_PAIRS: frozenset[tuple[EngineGroup, str]] = frozenset(
    {
        ("G2", "F06"),  # ЯМЗ-536 OP/REP manuals lack clutch service/repair procedures (SAE flywheel interface only).
        ("G2", "F07"),
        ("G3", "F07"),
        ("G4", "F07"),
        ("G3", "F10"),
        ("G4", "F10"),
    }
)

_CANONICAL_ENGINE_MAP: dict[str, tuple[str, EngineGroup]] = {
    "ямз236м2": ("ЯМЗ-236М2", "G1"),
    "yamz236m2": ("ЯМЗ-236М2", "G1"),
    "ymz236m2": ("ЯМЗ-236М2", "G1"),
    "ямз236": ("ЯМЗ-236М2", "G1"),
    "yamz236": ("ЯМЗ-236М2", "G1"),
    "ymz236": ("ЯМЗ-236М2", "G1"),
    "ямз536": ("ЯМЗ-536", "G2"),
    "yamz536": ("ЯМЗ-536", "G2"),
    "ymz536": ("ЯМЗ-536", "G2"),
    "змз523410": ("ЗМЗ-5234.10", "G3"),
    "zmz523410": ("ЗМЗ-5234.10", "G3"),
    "змз5234": ("ЗМЗ-5234.10", "G3"),
    "zmz5234": ("ЗМЗ-5234.10", "G3"),
    "змз4090410": ("ЗМЗ-40904.10", "G4"),
    "zmz4090410": ("ЗМЗ-40904.10", "G4"),
    "змз40904": ("ЗМЗ-40904.10", "G4"),
    "zmz40904": ("ЗМЗ-40904.10", "G4"),
    "змз4090510": ("ЗМЗ-40905.10", "G4"),
    "zmz4090510": ("ЗМЗ-40905.10", "G4"),
    "змз40905": ("ЗМЗ-40905.10", "G4"),
    "zmz40905": ("ЗМЗ-40905.10", "G4"),
    "змз409": ("ЗМЗ-409", "G4"),
    "zmz409": ("ЗМЗ-409", "G4"),
}

_NON_ALNUM_RE = re.compile(r"[^a-zа-яё0-9]+", re.IGNORECASE)
_FOREIGN_409051_RE = re.compile(r"409051", re.IGNORECASE)


def _engine_key(engine_model: str) -> str:
    if not isinstance(engine_model, str) or not engine_model.strip():
        raise ValueError("engine_model must be a non-empty string")
    raw = engine_model.strip()
    if _FOREIGN_409051_RE.search(raw):
        raise ValueError(f"Unsupported engine model: {engine_model!r}")
    return _NON_ALNUM_RE.sub("", raw.lower().replace("ё", "е"))


def normalize_engine_model(engine_model: str) -> str:
    """Resolve an engine designation to its canonical form or raise ValueError if unsupported."""
    key = _engine_key(engine_model)
    entry = _CANONICAL_ENGINE_MAP.get(key)
    if entry is None:
        raise ValueError(f"Unsupported engine model: {engine_model!r}")
    return entry[0]


def resolve_engine_group(engine_model: str) -> EngineGroup:
    """Resolve an engine model designation to its canonical engine group (G1..G4)."""
    key = _engine_key(engine_model)
    entry = _CANONICAL_ENGINE_MAP.get(key)
    if entry is None:
        raise ValueError(f"Unsupported engine model: {engine_model!r}")
    return entry[1]


class ManualRegistry(EngineCapabilityPort):
    """Engine-to-manual catalog and 3-state fault capability resolver."""

    def __init__(self, manuals: Sequence[ManualRecord] = OFFICIAL_MANUALS) -> None:
        self._manuals: tuple[ManualRecord, ...] = tuple(manuals)
        self._by_id: dict[str, ManualRecord] = {m.document_id: m for m in self._manuals}
        self._by_group: dict[EngineGroup, tuple[ManualRecord, ...]] = {}
        grouped: dict[EngineGroup, list[ManualRecord]] = {"G1": [], "G2": [], "G3": [], "G4": []}
        for rec in self._manuals:
            grouped[rec.engine_group].append(rec)
        for grp, recs in grouped.items():
            self._by_group[grp] = tuple(recs)

    @property
    def manuals(self) -> tuple[ManualRecord, ...]:
        """Return all registered manual records."""
        return self._manuals

    def get_engine_group(self, engine_model: str) -> str:
        """Return canonical engine group ('G1'..'G4') for a supported engine model."""
        return resolve_engine_group(engine_model)

    def get_documents_for_engine(self, engine_model: str) -> tuple[ManualRecord, ...]:
        """Return all manual records applicable to the given engine model."""
        group = resolve_engine_group(engine_model)
        canonical = normalize_engine_model(engine_model)
        docs = self._by_group.get(group, ())
        if canonical == "ЗМЗ-409":
            return docs
        matched = tuple(doc for doc in docs if canonical in doc.engine_models)
        return matched or docs

    def get_capability_status(self, engine_model: str, fault_code: str) -> CapabilityStatus:
        """Classify whether fault_code is supported, physically impossible, or uncovered for engine_model."""
        group = resolve_engine_group(engine_model)
        if not isinstance(fault_code, str) or not fault_code.strip():
            raise ValueError("fault_code must be a non-empty string")
        code = fault_code.strip().upper()
        if code not in _VALID_FAULT_CODES:
            raise ValueError(f"Unsupported fault code: {fault_code!r}")
        pair = (group, code)
        if pair in PHYSICALLY_IMPOSSIBLE_PAIRS:
            return CapabilityStatus.PHYSICALLY_IMPOSSIBLE
        if pair in NOT_COVERED_IN_MANUAL_PAIRS:
            return CapabilityStatus.NOT_COVERED_IN_ENGINE_MANUAL
        return CapabilityStatus.SUPPORTED_IN_MANUAL

    def get_manual_record(self, document_id: str) -> ManualRecord | None:
        """Return ManualRecord by document_id or None if not registered."""
        if not isinstance(document_id, str) or not document_id.strip():
            return None
        return self._by_id.get(document_id.strip())


DEFAULT_MANUAL_REGISTRY = ManualRegistry(OFFICIAL_MANUALS)


def get_engine_group(engine_model: str) -> str:
    """Module-level convenience wrapper for DEFAULT_MANUAL_REGISTRY.get_engine_group."""
    return DEFAULT_MANUAL_REGISTRY.get_engine_group(engine_model)


def get_documents_for_engine(engine_model: str) -> tuple[ManualRecord, ...]:
    """Module-level convenience wrapper for DEFAULT_MANUAL_REGISTRY.get_documents_for_engine."""
    return DEFAULT_MANUAL_REGISTRY.get_documents_for_engine(engine_model)


def get_capability_status(engine_model: str, fault_code: str) -> CapabilityStatus:
    """Module-level convenience wrapper for DEFAULT_MANUAL_REGISTRY.get_capability_status."""
    return DEFAULT_MANUAL_REGISTRY.get_capability_status(engine_model, fault_code)


def get_manual_record(document_id: str) -> ManualRecord | None:
    """Module-level convenience wrapper for DEFAULT_MANUAL_REGISTRY.get_manual_record."""
    return DEFAULT_MANUAL_REGISTRY.get_manual_record(document_id)

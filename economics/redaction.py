"""Secret redaction, correlation ID validation, and raw-manual/prompt log prevention."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

SAFE_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9А-Яа-яЁё._:\-]{1,128}$")

SECRET_KEY_RE = re.compile(
    r"(?:api[_-]?key|secret|token|password|passwd|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)

SAFE_TELEMETRY_KEY_RE = re.compile(
    r"^(?:"
    r"(?:input|output|prompt|completion|total|cached|cached_input|max|"
    r"reserved(?:_llm)?(?:_input|_output|_total)?|"
    r"gross_reserved(?:_llm)?(?:_input|_output|_total)?|"
    r"observed(?:_input|_output|_total|_cached_input)?|"
    r"reported(?:_input|_output|_total|_cached_input)?|"
    r"settled(?:_llm)?(?:_input|_output|_total)?|"
    r"effective_committed|"
    r"estimated(?:_proxy|_input|_output|_total)?|"
    r"partial(?:_input|_output)|"
    r"system|history_context|manual_evidence|user_query|tool_schema|framing|"
    r"embedding|query_embedding)_tokens(?:_est)?"
    r"|valid_(?:input|output)_tokens"
    r"|observed_tokens_known"
    r"|tokenizer_id"
    r"|tokens_per_second"
    r"|[a-z0-9_]+_tokens_per_second"
    r"|token_count"
    r"|reserve_to_observed_token_ratio"
    r")$",
    re.IGNORECASE,
)

FORBIDDEN_CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "messages",
        "prompt",
        "system_prompt",
        "user_prompt",
        "raw_content",
        "content",
        "excerpt",
        "verbatim_quote",
        "chunk_text",
        "manual_text",
        "pdf_text",
        "raw_response",
        "raw_body",
        "headers",
        "authorization",
        "api_key",
        "x_chat_token",
        "x_session_token",
        "x-chat-token",
        "x-session-token",
    }
)

BEARER_VALUE_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-/+=]+", re.IGNORECASE)
BASIC_AUTH_VALUE_RE = re.compile(r"(Basic\s+)[A-Za-z0-9+/=]{8,}", re.IGNORECASE)
QUERY_SECRET_RE = re.compile(
    r"([?&](?:api[_-]?key|key|token|access_token|secret|password|auth)=)[^&\s\"']+",
    re.IGNORECASE,
)
HEADER_SECRET_RE = re.compile(
    r"((?:x-api-key|x-goog-api-key|x-chat-token|x-session-token|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*)"
    r"(?!\*\*\*REDACTED\*\*\*)[^\s,;\"'&]+",
    re.IGNORECASE,
)
INLINE_KEY_VALUE_RE = re.compile(
    r"((?:sk|pk|key|token|ghp|gho|AIza)[-_][A-Za-z0-9._\-]{8,})",
)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


class TelemetrySanitizer:
    """Prevents secrets, raw prompts, and manual excerpts from entering telemetry or reports."""

    REDACTED = "***REDACTED***"
    STRIPPED_CONTENT = "[CONTENT_OMITTED_BY_POLICY]"

    @classmethod
    def sha256_text(cls, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def hash_identifier(cls, raw_id: str, *, prefix: str = "id") -> str:
        digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
        return f"{prefix}-{digest}"

    @classmethod
    def sanitize_correlation_id(cls, value: str | None, *, fallback_prefix: str = "id") -> str | None:
        if value is None:
            return None
        cleaned = CONTROL_CHARS_RE.sub("", str(value)).strip()
        if not cleaned:
            return None
        redacted = cls.redact_text(cleaned)
        if redacted != cleaned or not SAFE_CORRELATION_ID_RE.match(cleaned):
            return cls.hash_identifier(cleaned, prefix=fallback_prefix)
        return cleaned

    @classmethod
    def is_secret_key(cls, key: str) -> bool:
        if SAFE_TELEMETRY_KEY_RE.match(key):
            return False
        return bool(SECRET_KEY_RE.search(key))

    @classmethod
    def is_forbidden_content_key(cls, key: str) -> bool:
        return key.strip().lower() in FORBIDDEN_CONTENT_KEYS

    @classmethod
    def redact_text(cls, text: str) -> str:
        out = BEARER_VALUE_RE.sub(r"\1" + cls.REDACTED, text)
        out = BASIC_AUTH_VALUE_RE.sub(r"\1" + cls.REDACTED, out)
        out = QUERY_SECRET_RE.sub(r"\1" + cls.REDACTED, out)
        out = HEADER_SECRET_RE.sub(r"\1" + cls.REDACTED, out)
        out = INLINE_KEY_VALUE_RE.sub(cls.REDACTED, out)
        return out

    @classmethod
    def sanitize_error_summary(cls, message: str | None, *, max_chars: int = 240) -> str | None:
        if message is None:
            return None
        one_line = CONTROL_CHARS_RE.sub(" ", str(message)).strip()
        if not one_line:
            return None
        redacted = cls.redact_text(one_line)
        if len(redacted) > max_chars:
            return redacted[: max_chars - 3].rstrip() + "..."
        return redacted

    @classmethod
    def sanitize_metadata(cls, data: Mapping[str, Any] | None, *, max_str_len: int = 160) -> dict[str, Any]:
        """Sanitize event metadata by redacting secrets, stripping raw text fields, and bounding strings."""
        if not data:
            return {}
        return cls._sanitize_mapping(data, max_str_len=max_str_len, depth=0)

    @classmethod
    def _sanitize_mapping(cls, data: Mapping[str, Any], *, max_str_len: int, depth: int) -> dict[str, Any]:
        if depth > 4:
            return {"_truncated": True}
        out: dict[str, Any] = {}
        for key, value in data.items():
            key_str = str(key)
            if cls.is_secret_key(key_str):
                out[key_str] = cls.REDACTED
                continue
            if cls.is_forbidden_content_key(key_str):
                out[key_str] = cls.STRIPPED_CONTENT
                continue
            out[key_str] = cls._sanitize_value(value, max_str_len=max_str_len, depth=depth + 1)
        return out

    @classmethod
    def _sanitize_value(cls, value: Any, *, max_str_len: int, depth: int) -> Any:
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            clean = cls.redact_text(CONTROL_CHARS_RE.sub(" ", value).strip())
            if len(clean) > max_str_len:
                return clean[: max_str_len - 3].rstrip() + "..."
            return clean
        if isinstance(value, Mapping):
            return cls._sanitize_mapping(value, max_str_len=max_str_len, depth=depth)
        if isinstance(value, (list, tuple)):
            return [cls._sanitize_value(item, max_str_len=max_str_len, depth=depth + 1) for item in value[:32]]
        return cls.sanitize_error_summary(str(value), max_chars=max_str_len)

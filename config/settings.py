"""Layer-0 runtime configuration with zero internal project imports."""

from __future__ import annotations

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

CANONICAL_ENV_VARS: tuple[str, ...] = (
    "DM_HOST",
    "DM_PORT",
    "DM_LOG_LEVEL",
    "DM_ML_API_URL",
    "DM_TOIR_API_URL",
    "DM_HTTP_TIMEOUT_SECONDS",
    "DM_TOIR_TIMEOUT_SECONDS",
    "DM_LLM_TIMEOUT_SECONDS",
    "DM_LLM_CONTEXT_WINDOW",
    "DM_TURN_TIMEOUT_SECONDS",
    "DM_TOOL_TIMEOUT_SECONDS",
    "DM_DRAFT_TOOL_TIMEOUT_SECONDS",
    "DM_LLM_MAX_TOKENS",
    "DM_MAX_LLM_CALLS_PER_TURN",
    "DM_MAX_TOKENS_PER_TURN",
    "DM_VEHICLES_PATH",
    "DM_FAULT_TYPES_PATH",
    "DM_INDEX_DIR",
    "DM_MANUALS_DIR",
    "DM_SQLITE_PATH",
    "DM_TOKEN_SECRET",
    "DM_LLM_PROVIDER",
    "DM_LLM_BASE_URL",
    "DM_LLM_API_KEY",
    "DM_LLM_MODEL",
    "DM_LLM_CLOUD_BASE_URL",
    "DM_LLM_CLOUD_MODEL",
    "DM_LLM_CLOUD_API_KEY",
    "DM_LLM_CLOUD_TIMEOUT_SECONDS",
    "DM_ALLOW_EXTERNAL_MANUAL_EGRESS",
    "DM_LLM_TRUSTED_LOCAL_HOSTS",
    "DM_LLM_DAILY_BUDGET_USD",
    "DM_WARNING_CONFIDENCE_THRESHOLD",
    "DM_MIN_TICKET_CONFIDENCE",
    "DM_ENABLE_VOICE_INPUT",
    "DM_RATE_LIMIT_PER_MIN",
    "DM_DOMAIN",
)


class Settings(BaseSettings):
    """Application settings loaded lazily from environment variables and optional .env file.

    Filesystem paths are intentionally not checked for disk existence at instantiation time.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    dm_host: str = Field(default="0.0.0.0")
    dm_port: int = Field(default=8000, ge=1, le=65535)
    dm_log_level: str = Field(default="INFO")

    dm_ml_api_url: str = Field(
        default="http://127.0.0.1:8001",
        validation_alias=AliasChoices("DM_ML_API_URL", "MOCK_ML_URL"),
    )
    dm_toir_api_url: str = Field(
        default="http://127.0.0.1:8002",
        validation_alias=AliasChoices("DM_TOIR_API_URL", "MOCK_TOIR_URL"),
    )

    dm_http_timeout_seconds: float = Field(default=15.0, gt=0.0)
    dm_toir_timeout_seconds: float = Field(default=10.0, gt=0.0)
    dm_llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    dm_llm_context_window: int = Field(default=8192, ge=512)
    dm_turn_timeout_seconds: float = Field(default=120.0, gt=0.0)
    dm_tool_timeout_seconds: float = Field(default=15.0, gt=0.0)
    dm_draft_tool_timeout_seconds: float = Field(default=60.0, gt=0.0)
    dm_llm_max_tokens: int = Field(default=1024, ge=1)
    dm_max_llm_calls_per_turn: int = Field(default=8, ge=1)
    dm_max_tokens_per_turn: int = Field(default=40000, ge=1)

    dm_vehicles_path: str = Field(default="fixtures/vehicles_fixture.json")
    dm_fault_types_path: str = Field(default="fixtures/fault_types.json")
    dm_index_dir: str = Field(default="fixtures/index")
    dm_manuals_dir: str = Field(default="")
    dm_sqlite_path: str = Field(default="data/state/digital_mechanic.sqlite3")

    dm_token_secret: str = Field(default="dev-only-change-me")
    dm_llm_provider: str = Field(default="openai_compat")
    dm_llm_base_url: str = Field(default="http://127.0.0.1:11434/v1")
    dm_llm_api_key: str = Field(default="")
    dm_llm_model: str = Field(default="qwen2.5:14b")
    dm_llm_cloud_base_url: str = Field(default="")
    dm_llm_cloud_model: str = Field(default="")
    dm_llm_cloud_api_key: str = Field(default="")
    dm_llm_cloud_timeout_seconds: float = Field(default=20.0, gt=0.0)
    dm_allow_external_manual_egress: bool = Field(default=False)
    dm_llm_trusted_local_hosts: str = Field(
        default="localhost,127.0.0.1,::1,host.docker.internal,ollama,vllm,llm,llama-server",
    )
    dm_llm_daily_budget_usd: float = Field(default=10.0, ge=0.0)

    dm_warning_confidence_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("DM_WARNING_CONFIDENCE_THRESHOLD", "DM_CONFIDENCE_WARNING_MIN"),
    )
    dm_min_ticket_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    dm_enable_voice_input: bool = Field(default=True)
    dm_rate_limit_per_min: int = Field(default=60, ge=1)
    dm_domain: str = Field(default="localhost")

    @field_validator("dm_log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("dm_ml_api_url", "dm_toir_api_url", "dm_llm_base_url", "dm_domain", mode="before")
    @classmethod
    def _strip_endpoints(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    def trusted_local_hosts(self) -> tuple[str, ...]:
        """Return normalized lowercase hostnames allowed without external egress opt-in."""
        return tuple(host.strip().lower() for host in self.dm_llm_trusted_local_hosts.split(",") if host.strip())

    def worst_case_llm_budget_seconds(self) -> float:
        """Return the worst-case cumulative LLM timeout budget for a single turn."""
        return float(self.dm_max_llm_calls_per_turn * self.dm_llm_timeout_seconds)

    def validate_production_safety(self) -> list[str]:
        """Return warning codes for settings unsafe in production deployments."""
        warnings: list[str] = []
        if self.dm_token_secret.strip() in {"", DEFAULT_INSECURE_TOKEN_SECRET}:
            warnings.append("INSECURE_DEFAULT_TOKEN_SECRET")
        if self.dm_min_ticket_confidence <= 0.0:
            warnings.append("TICKET_CONFIDENCE_FLOOR_DISABLED")
        if self.worst_case_llm_budget_seconds() > self.dm_turn_timeout_seconds:
            warnings.append("LLM_BUDGET_EXCEEDS_TURN_TIMEOUT")
        return warnings


DEFAULT_INSECURE_TOKEN_SECRET = "dev-only-change-me"


def get_settings() -> Settings:
    """Create a Settings instance from the current environment."""
    return Settings()

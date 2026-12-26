"""Settings, read once from the environment. A blank value counts as unset."""
import os
import secrets
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _text(name: str, default: str = "") -> str:
    return (os.getenv(name) or "").strip() or default


def _int(name: str, default: int) -> int:
    return int(_text(name, str(default)))


def _flag(name: str, default: bool) -> bool:
    return _text(name, "true" if default else "false").lower() in ("1", "true", "yes", "on")


def _list(name: str) -> list[str]:
    return [item.strip() for item in _text(name).split(",") if item.strip()]


def _database_url() -> str:
    url = _text("DATABASE_URL", "sqlite:///./rams.db")
    # Render and Heroku hand out postgres:// URLs; SQLAlchemy wants the driver named.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


@dataclass(frozen=True)
class Allowance:
    questions_per_day: int
    sources_per_day: int
    pages_per_source: int


@dataclass(frozen=True)
class Settings:
    production: bool = _text("ENVIRONMENT", "development").lower() == "production"
    database_url: str = _database_url()
    allowed_origins: list[str] = field(default_factory=lambda: _list("ALLOWED_ORIGINS"))

    # Sign-in
    jwt_secret: str = _text("JWT_SECRET")
    access_minutes: int = _int("ACCESS_TOKEN_EXPIRE_MINUTES", 30)
    refresh_days: int = _int("REFRESH_TOKEN_EXPIRE_DAYS", 30)
    google_client_id: str = _text("GOOGLE_CLIENT_ID")
    super_admin_emails: list[str] = field(
        default_factory=lambda: [e.lower() for e in _list("SUPER_ADMIN_EMAILS")])
    allow_guests: bool = _flag("ALLOW_GUESTS", True)
    super_admin_pin: str = _text("SUPER_ADMIN_PIN")
    # The header your host sets to the visitor's address, such as CF-Connecting-IP.
    client_ip_header: str = _text("CLIENT_IP_HEADER")

    # RAMS answers by itself. An outside language model is only used when this is switched on as well as given a key.
    use_language_model: bool = _flag("USE_LANGUAGE_MODEL", False)
    gemini_api_key: str = _text("GEMINI_API_KEY")
    gemini_answer_model: str = _text("GEMINI_ANSWER_MODEL", "gemini-helium")
    gemini_fast_model: str = _text("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
    gemini_embedding_model: str = _text("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    embedding_dimensions: int = _int("EMBEDDING_DIMENSIONS", 768)
    # Any OpenAI-compatible server: OpenRouter, AI Pipe, Ollama, vLLM...
    openai_api_key: str = _text("OPENAI_API_KEY", _text("AI_PIPE_API_KEY"))
    openai_base_url: str = _text(
        "OPENAI_BASE_URL", "https://aipipe.org/openrouter/v1" if _text("AI_PIPE_API_KEY") else "")
    openai_answer_model: str = _text("OPENAI_ANSWER_MODEL", "openai/gpt-4o-mini")
    openai_fast_model: str = _text("OPENAI_FAST_MODEL", _text("OPENAI_ANSWER_MODEL", "openai/gpt-4o-mini"))
    openai_embedding_model: str = _text("OPENAI_EMBEDDING_MODEL")

    # Reading
    user_agent: str = _text("READER_USER_AGENT", "Mozilla/5.0 (compatible; DocumentReader/1.0)")
    reader_fallback: str = _text("READER_FALLBACK_URL", "https://r.jina.ai/")
    use_reader_fallback: bool = _flag("USE_READER_FALLBACK", True)
    allow_private_addresses: bool = _flag("ALLOW_PRIVATE_ADDRESSES", False)
    max_file_mb: int = _int("MAX_FILE_MB", 30)
    concurrent_sources: int = _int("CONCURRENT_SOURCES", 3)

    # Answering
    full_context_chars: int = _int("FULL_CONTEXT_CHARS", 60_000)
    max_cached_chunks: int = _int("MAX_CACHED_CHUNKS", 40_000)

    guest: Allowance = Allowance(
        _int("GUEST_QUESTIONS_PER_DAY", 300), _int("GUEST_SOURCES_PER_DAY", 10), _int("GUEST_PAGES_PER_SOURCE", 25))
    member: Allowance = Allowance(
        _int("MEMBER_QUESTIONS_PER_DAY", 3000), _int("MEMBER_SOURCES_PER_DAY", 60), _int("MEMBER_PAGES_PER_SOURCE", 150))

    def allowance(self, role: str) -> Allowance:
        return self.guest if role == "guest" else self.member


def _load() -> Settings:
    loaded = Settings()
    if loaded.production:
        if len(loaded.jwt_secret) < 32:
            raise RuntimeError("JWT_SECRET must be set to at least 32 characters in production.")
        if loaded.allow_private_addresses:
            raise RuntimeError("ALLOW_PRIVATE_ADDRESSES must stay off in production.")
    elif not loaded.jwt_secret:
        # Development convenience: sign-ins last until the server restarts.
        object.__setattr__(loaded, "jwt_secret", secrets.token_hex(32))
    return loaded


settings = _load()

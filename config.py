"""All runtime settings, read once from the environment.

Required in production: DATABASE_URL, JWT_SECRET, JWT_REFRESH_SECRET,
COHERE_API_KEY, GOOGLE_API_KEY (or OPENROUTER_API_KEY), ADMIN_PASSWORD,
ALLOWED_ORIGINS.
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _list(name: str) -> list[str]:
    return [item.strip().rstrip("/") for item in os.getenv(name, "").split(",") if item.strip()]


ENVIRONMENT = os.getenv("ENVIRONMENT", "production")
IS_PRODUCTION = ENVIRONMENT == "production"

DATABASE_URL = os.getenv("DATABASE_URL", "")

# Browser origins allowed to call the API (the dashboard and the chat widget).
# Example: https://oracle-ai-frontend.vercel.app,http://localhost:3000
ALLOWED_ORIGINS = _list("ALLOWED_ORIGINS")

# Auth
JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_REFRESH_SECRET = os.getenv("JWT_REFRESH_SECRET", "")
ACCESS_TOKEN_MINUTES = _int("ACCESS_TOKEN_MINUTES", 60)
REFRESH_TOKEN_DAYS = _int("REFRESH_TOKEN_DAYS", 7)
DEMO_TOKEN_MINUTES = _int("DEMO_TOKEN_MINUTES", 60)
# The dashboard and API usually live on different sites (Vercel and Render), so the
# refresh cookie must be SameSite=None and Secure in production.
COOKIE_SECURE = _bool("COOKIE_SECURE", IS_PRODUCTION)
COOKIE_SAMESITE = os.getenv("COOKIE_SAMESITE", "none" if IS_PRODUCTION else "lax")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
ADMIN_DISPLAY_NAME = os.getenv("ADMIN_DISPLAY_NAME", ADMIN_USERNAME)

# Read-only demo access to the dashboard for portfolio visitors.
DEMO_ENABLED = _bool("DEMO_ENABLED", True)

# Embeddings and search (Cohere)
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_EMBED_MODEL = os.getenv("COHERE_EMBED_MODEL", "embed-v4.0")
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")
USE_RERANK = _bool("USE_RERANK", True)
EMBED_DIMENSIONS = 1536

# Answer writing (Google's Gemma through the official Gemini API, then OpenRouter as backup)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "https://jaeferkemal.pro.et")
LLM_TIMEOUT_SECONDS = _int("LLM_TIMEOUT_SECONDS", 40)

# Abuse limits for the public chat
# X-Forwarded-For on Render is: <whatever the caller sent>, <visitor>, <Cloudflare edge>, <Render proxy>
# (measured on the live service), so the visitor's address is the 3rd entry from the right. Anything further
# left can be forged by the caller. Set 0 to use the first entry (only for hosts without a trusted proxy chain).
TRUSTED_PROXY_HOPS = _int("TRUSTED_PROXY_HOPS", 3)
# Visitor chats older than this are deleted on startup. Sample and admin chats are kept.
VISITOR_CHAT_RETENTION_DAYS = _int("VISITOR_CHAT_RETENTION_DAYS", 14)
QUERY_LIMIT_PER_MINUTE = _int("QUERY_LIMIT_PER_MINUTE", 6)
QUERY_LIMIT_PER_DAY = _int("QUERY_LIMIT_PER_DAY", 40)
QUERY_GLOBAL_LIMIT_PER_DAY = _int("QUERY_GLOBAL_LIMIT_PER_DAY", 1500)
LOGIN_LIMIT_PER_MINUTE = _int("LOGIN_LIMIT_PER_MINUTE", 5)
MAX_QUESTION_CHARS = _int("MAX_QUESTION_CHARS", 1000)

# Uploads
UPLOAD_MAX_MB = _int("UPLOAD_MAX_MB", 10)
UPLOAD_EXTENSIONS = {"pdf", "docx", "txt", "md"}


def check_required() -> list[str]:
    """Names of settings that are missing. Startup refuses to run in production if any are."""
    missing = []
    for name, value in [
        ("DATABASE_URL", DATABASE_URL),
        ("JWT_SECRET", JWT_SECRET),
        ("JWT_REFRESH_SECRET", JWT_REFRESH_SECRET),
        ("COHERE_API_KEY", COHERE_API_KEY),
    ]:
        if not value:
            missing.append(name)
    if not (GOOGLE_API_KEY or OPENROUTER_API_KEY):
        missing.append("GOOGLE_API_KEY or OPENROUTER_API_KEY")
    if IS_PRODUCTION and not ALLOWED_ORIGINS:
        missing.append("ALLOWED_ORIGINS")
    for name, secret in [("JWT_SECRET", JWT_SECRET), ("JWT_REFRESH_SECRET", JWT_REFRESH_SECRET)]:
        if secret and len(secret) < 32:
            missing.append(f"{name} (must be at least 32 characters)")
    return missing

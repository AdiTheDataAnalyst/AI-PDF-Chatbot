"""
Central configuration for PDF Intelligence.

Everything tunable lives here so the other modules stay free of magic numbers.
Secrets (the Gemini API key) are NEVER hardcoded:
  * locally  -> read from the `.env` file (python-dotenv) or the environment
  * cloud    -> read from Streamlit secrets (Streamlit Community Cloud)
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load variables from .env (if the file exists). Real environment variables win.
load_dotenv(BASE_DIR / ".env")


def _int_env(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to a default."""
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


# ----------------------------------------------------------------------------
# Branding
# ----------------------------------------------------------------------------
APP_NAME = "PDF Intelligence"
APP_TAGLINE = "Chat with Your Documents"
LOGO_PATH = BASE_DIR / "assets" / "logo.png"

# ----------------------------------------------------------------------------
# Gemini models (override through environment variables / Streamlit secrets)
# ----------------------------------------------------------------------------
# Model IDs change over time. If you get a "model not found" error, look up the
# current IDs at https://ai.google.dev/gemini-api/docs/models and set GEMINI_MODEL.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

# One fixed embedding size for BOTH documents and queries (keeps vectors compatible).
# gemini-embedding-001 supports 128-3072; 768 is a good size/quality trade-off.
EMBEDDING_DIM = _int_env("EMBEDDING_DIM", 768)
EMBEDDING_BATCH_SIZE = 50  # chunks per embedding request (API limit is 100)

# Generation settings
TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 4096  # generous: some Gemini models spend tokens "thinking"

# Retry policy for rate limits (HTTP 429) and temporary outages (HTTP 5xx)
API_MAX_RETRIES = 3
API_RETRY_BASE_DELAY = 2.0  # seconds; doubles each retry (2s, 4s, 8s)

# ----------------------------------------------------------------------------
# Upload limits
# ----------------------------------------------------------------------------
MAX_FILE_SIZE_MB = 20
MAX_FILES = 10
MAX_PAGES_PER_PDF = 500

# ----------------------------------------------------------------------------
# Chunking + retrieval defaults (adjustable in the sidebar)
# ----------------------------------------------------------------------------
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 200    # characters shared between neighbouring chunks
TOP_K = 5              # chunks retrieved per question
MIN_SIMILARITY = 0.30  # chunks scoring below this are treated as irrelevant
MAX_HISTORY_TURNS = 6  # recent chat turns sent to Gemini for follow-ups

# Sessions' vector collections are removed from memory after this much idle time
SESSION_TTL_SECONDS = 6 * 60 * 60

NOT_FOUND_MESSAGE = "I could not find this information in the uploaded documents."

# ----------------------------------------------------------------------------
# API key handling
# ----------------------------------------------------------------------------
_KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_PLACEHOLDERS = {"", "your_api_key_here", "your-api-key-here", "changeme"}


def _clean_key(value: object) -> str:
    """Strip whitespace/quotes and ignore obvious placeholder values."""
    key = str(value or "").strip().strip('"').strip("'").strip()
    return "" if key.lower() in _PLACEHOLDERS else key


def get_api_key() -> str:
    """
    Return the Gemini API key or an empty string when none is configured.

    Lookup order: environment / .env  ->  Streamlit secrets.
    The key is never printed or logged anywhere in this project.
    """
    for name in _KEY_NAMES:
        key = _clean_key(os.getenv(name))
        if key:
            return key

    try:  # Streamlit secrets (used on Streamlit Community Cloud)
        import streamlit as st

        for name in _KEY_NAMES:
            if name in st.secrets:
                key = _clean_key(st.secrets[name])
                if key:
                    return key
    except Exception:  # no secrets file / not running inside Streamlit
        pass
    return ""

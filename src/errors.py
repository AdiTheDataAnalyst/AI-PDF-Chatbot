"""
Custom exceptions and helpers that turn raw Gemini SDK errors into friendly,
user-facing messages.

Every exception carries `user_message` (safe to show in the UI) and an optional
`detail` string (for logs only; API keys are redacted before it is stored).
"""
from __future__ import annotations

import re

from google.genai import errors as genai_errors

# Google API keys start with "AIza"; redact anything that looks like one.
_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


def redact_secrets(text: str) -> str:
    """Remove anything that looks like an API key from a string."""
    return _KEY_PATTERN.sub("[REDACTED_API_KEY]", text or "")


class PDFIntelligenceError(Exception):
    """Base class for all application errors."""

    default_message = "Something went wrong. Please try again."

    def __init__(self, user_message: str | None = None, *, detail: str = ""):
        self.user_message = user_message or self.default_message
        self.detail = redact_secrets(detail)
        super().__init__(self.user_message)


# --- Configuration ------------------------------------------------------------
class MissingAPIKeyError(PDFIntelligenceError):
    default_message = (
        "No Gemini API key found. Add GEMINI_API_KEY to your .env file (local) or to "
        "Streamlit secrets (cloud), or paste a key in the sidebar."
    )


# --- PDF problems ---------------------------------------------------------------
class PDFProcessingError(PDFIntelligenceError):
    default_message = "This PDF could not be processed."


class UnsupportedFileTypeError(PDFProcessingError):
    pass


class FileTooLargeError(PDFProcessingError):
    pass


class CorruptedPDFError(PDFProcessingError):
    pass


class PasswordProtectedPDFError(PDFProcessingError):
    pass


class EmptyPDFError(PDFProcessingError):
    pass


class NoExtractableTextError(PDFProcessingError):
    pass


# --- Gemini API problems --------------------------------------------------------
class GeminiAPIError(PDFIntelligenceError):
    default_message = "Gemini returned an unexpected error. Please try again."


class InvalidAPIKeyError(GeminiAPIError):
    default_message = (
        "Your Gemini API key was rejected. Check that it is correct, active and "
        "enabled for the Gemini API."
    )


class QuotaExceededError(GeminiAPIError):
    default_message = (
        "The Gemini API quota or rate limit was reached. Please wait a minute and try "
        "again, or check your plan and billing in Google AI Studio."
    )


class ServiceUnavailableError(GeminiAPIError):
    default_message = "The Gemini service is temporarily unavailable. Please try again in a moment."


class EmbeddingError(GeminiAPIError):
    default_message = "Could not generate embeddings for your document. Please try again."


class GenerationError(GeminiAPIError):
    default_message = "Gemini could not generate an answer. Please try again."


# --- Vector database ---------------------------------------------------------------
class VectorStoreError(PDFIntelligenceError):
    default_message = (
        "The document database reported an error. Try removing the documents and "
        "uploading them again."
    )


def translate_api_error(
    exc: Exception, fallback: type[GeminiAPIError] | None = None
) -> GeminiAPIError:
    """
    Convert any exception raised by the google-genai SDK (or the network layer)
    into one of our friendly GeminiAPIError subclasses.
    """
    fallback = fallback or GeminiAPIError
    if isinstance(exc, GeminiAPIError):
        return exc

    detail = f"{type(exc).__name__}: {exc}"
    text = str(exc).lower()

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if (
            code in (401, 403)
            or "api key not valid" in text
            or "api_key_invalid" in text
            or "api key expired" in text
        ):
            return InvalidAPIKeyError(detail=detail)
        if code == 429 or "resource_exhausted" in text:
            return QuotaExceededError(detail=detail)
        if code in (500, 502, 503, 504) or "overloaded" in text:
            return ServiceUnavailableError(detail=detail)
        if code == 404:
            return fallback(
                "The configured Gemini model was not found. Check GEMINI_MODEL / "
                "EMBEDDING_MODEL against Google's current model list.",
                detail=detail,
            )
        return fallback(detail=detail)

    if any(w in text for w in ("timed out", "timeout", "connection", "connect error", "network")):
        return ServiceUnavailableError(detail=detail)
    return fallback(detail=detail)

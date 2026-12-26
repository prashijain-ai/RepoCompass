"""Day 2 - free-tier LLM access with fallback: Gemini first, then Groq.

Plain HTTPS (urllib), no vendor SDKs, so a package rename can't break the app and the
fallback logic is easy to test. API keys travel in headers, never in URLs or log lines.

Model names change often on free tiers: override with GEMINI_MODEL / GROQ_MODEL and
check the providers' current docs for what the free tier allows.
"""
from __future__ import annotations

import json
import logging
import os
import re
import ssl
import urllib.error
import urllib.request
from typing import Callable, TypeVar

import certifi
from pydantic import BaseModel, ValidationError

log = logging.getLogger("RepoCompass.llm")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
TIMEOUT_SECONDS = 60
_SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

T = TypeVar("T", bound=BaseModel)


class ProviderError(RuntimeError):
    """One provider failed (rate limit, bad key, timeout, empty reply). Try the next one."""


class LLMUnavailable(RuntimeError):
    """Every configured provider failed, or none is configured."""


def _post_json(url: str, payload: dict, headers: dict, timeout: int = TIMEOUT_SECONDS) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        # A real User-Agent matters: some API gateways reject the default "Python-urllib".
        headers={"Content-Type": "application/json", "User-Agent": "RepoCompass/0.1", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CONTEXT) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")[:200]
        raise ProviderError(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        raise ProviderError(f"{type(e).__name__}: {e}") from e


def _call_gemini(key: str, system: str, user: str) -> str:
    data = _post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
        },
        {"x-goog-api-key": key},
    )
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError("gemini returned no text (blocked or empty)") from e
    if not text.strip():
        raise ProviderError("gemini returned empty text")
    return text


def _call_groq(key: str, system: str, user: str) -> str:
    data = _post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": GROQ_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},  # the system prompt must mention JSON
            "temperature": 0.2,
        },
        {"Authorization": f"Bearer {key}"},
    )
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError("groq returned no text") from e


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _parse(raw: str, schema: type[T]) -> T:
    return schema.model_validate_json(_FENCE.sub("", raw.strip()))


class LLMClient:
    """Gemini -> Groq. Keys passed in (bring-your-own-key) replace the server's keys entirely,
    so a visitor's own key never spends the shared quota."""

    def __init__(self, gemini_key: str | None = None, groq_key: str | None = None):
        if gemini_key or groq_key:
            g, q = gemini_key, groq_key
        else:
            g, q = os.environ.get("GEMINI_API_KEY"), os.environ.get("GROQ_API_KEY")
        self.providers: list[tuple[str, str, Callable[[str, str, str], str]]] = []
        if g:
            self.providers.append(("gemini", g, _call_gemini))
        if q:
            self.providers.append(("groq", q, _call_groq))

    def generate(self, system: str, user: str, schema: type[T]) -> tuple[T, str]:
        """Return (validated object, provider name). One repair retry per provider on bad JSON."""
        if not self.providers:
            raise LLMUnavailable("no API key configured (set GEMINI_API_KEY / GROQ_API_KEY or send your own)")
        errors: list[str] = []
        for name, key, call in self.providers:
            prompt = user
            for attempt in range(2):
                try:
                    raw = call(key, system, prompt)
                except ProviderError as e:
                    errors.append(f"{name}: {e}")
                    break  # provider is down or limited: go straight to the next one
                try:
                    return _parse(raw, schema), name
                except ValidationError as e:
                    prompt = (
                        f"{user}\n\nYour previous reply did not match the required JSON format. "
                        f"Reply with the corrected JSON object only. Problem: {str(e)[:300]}"
                    )
                    if attempt == 1:
                        errors.append(f"{name}: invalid JSON after retry")
            log.warning("provider %s failed (%s), trying next", name, errors[-1] if errors else "unknown")
        raise LLMUnavailable("; ".join(errors))

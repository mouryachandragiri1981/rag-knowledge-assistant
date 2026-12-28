"""Rate-limited, retry-with-backoff, disk-cached Groq client wrapper for evals."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Callable

import groq as groq_sdk

from rag.config import Settings, get_settings


def _is_rate_limit_error(exc: Exception) -> bool:
    rate_limit_cls = getattr(groq_sdk, "RateLimitError", None)
    if rate_limit_cls is not None and isinstance(exc, rate_limit_cls):
        return True
    return getattr(exc, "status_code", None) == 429


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _build_response(
    text: str, prompt_tokens: int, completion_tokens: int
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


class _CompletionsProxy:
    def __init__(self, owner: "CachedGroqClient") -> None:
        self._owner = owner

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Any:
        return self._owner._create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )


class _ChatProxy:
    def __init__(self, owner: "CachedGroqClient") -> None:
        self.completions = _CompletionsProxy(owner)


class CachedGroqClient:
    """Drop-in Groq client wrapper with disk caching, pacing, and 429 backoff."""

    def __init__(
        self,
        *,
        raw_client: Any | None = None,
        cache_dir: str | Path | None = None,
        min_delay_s: float | None = None,
        max_retries: int | None = None,
        backoff_base_s: float | None = None,
        settings: Settings | None = None,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        cfg = settings or get_settings()
        self._raw_client = raw_client
        self.cache_dir = Path(cache_dir if cache_dir is not None else cfg.eval_cache_dir)
        self.min_delay_s = (
            cfg.groq_min_delay_s if min_delay_s is None else float(min_delay_s)
        )
        self.max_retries = (
            cfg.groq_max_retries if max_retries is None else int(max_retries)
        )
        self.backoff_base_s = (
            cfg.groq_backoff_base_s if backoff_base_s is None else float(backoff_base_s)
        )
        self._monotonic = monotonic_fn
        self._sleep = sleep_fn
        self._last_call_at: float | None = None
        self.cache_hits = 0
        self.cache_misses = 0
        self.chat = _ChatProxy(self)

    def _get_raw_client(self) -> Any:
        if self._raw_client is None:
            self._raw_client = groq_sdk.Groq(api_key=os.getenv("GROQ_API_KEY"))
        return self._raw_client

    @staticmethod
    def make_cache_key(
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _pace(self) -> None:
        if self.min_delay_s <= 0:
            return
        if self._last_call_at is not None:
            elapsed = self._monotonic() - self._last_call_at
            remaining = self.min_delay_s - elapsed
            if remaining > 0:
                self._sleep(remaining)

    def _create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        **kwargs: Any,
    ) -> Any:
        key = self.make_cache_key(model, messages, temperature, max_tokens)
        path = self._cache_path(key)

        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.cache_hits += 1
            return _build_response(
                text=data["text"],
                prompt_tokens=int(data.get("prompt_tokens", 0)),
                completion_tokens=int(data.get("completion_tokens", 0)),
            )

        self.cache_misses += 1
        raw_client = self._get_raw_client()

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                self._last_call_at = self._monotonic()
                response = raw_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs,
                )
                break
            except Exception as exc:
                if not _is_rate_limit_error(exc) or attempt >= self.max_retries:
                    raise
                last_exc = exc
                backoff = self.backoff_base_s * (2**attempt)
                retry_after = _retry_after_seconds(exc)
                wait_s = max(backoff, retry_after) if retry_after is not None else backoff
                self._sleep(wait_s)
        else:  # pragma: no cover
            if last_exc is not None:
                raise last_exc

        text = response.choices[0].message.content
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "text": text,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp_path.replace(path)

        return _build_response(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

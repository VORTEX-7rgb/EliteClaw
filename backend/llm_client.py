"""Minimal 2-provider LLM router (1 pinned primary + 1 automatic fallback).

Strictly enforces per-provider timeouts, native JSON responses, optional
single-shot repair on invalid JSON, and loud failure (no fake brief fallback).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
import re
import time
import httpx
from pydantic import ValidationError

from backend.prompts import SYSTEM_PROMPT, build_repair_prompt, build_user_prompt
from backend.schemas import LLMExtractionResult

logger = logging.getLogger(__name__)


class LLMConfigError(RuntimeError):
    """Raised when no server-side LLM API key is configured."""


class LLMProviderError(RuntimeError):
    """Raised when configured providers fail or produce invalid output."""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    model: str
    api_key: str


@dataclass(frozen=True)
class ExtractionMeta:
    extraction: LLMExtractionResult
    provider: str
    model: str
    latency_ms: int
    used_fallback: bool
    repair_attempted: bool


def _get_timeout_seconds() -> float:
    raw = os.getenv("LLM_TIMEOUT_SECONDS", "15").strip()
    try:
        parsed = float(raw)
        return max(5.0, min(parsed, 22.0))
    except ValueError:
        return 15.0


def _resolve_api_key(provider: str) -> str:
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return os.getenv("GEMINI_API_KEY", "").strip()
    if normalized == "groq":
        return os.getenv("GROQ_API_KEY", "").strip()
    if normalized == "openrouter":
        return os.getenv("OPENROUTER_API_KEY", "").strip()
    return ""


def _default_model_for(provider: str) -> str:
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return "gemini-flash-latest"
    if normalized == "groq":
        return "openai/gpt-oss-120b"
    if normalized == "openrouter":
        return "nvidia/nemotron-3.5-lightning:free"
    return ""


def get_configured_providers() -> list[ProviderSpec]:
    """Return at most 2 configured providers: [primary, fallback]."""
    specs: list[ProviderSpec] = []
    primary_name = os.getenv("PRIMARY_PROVIDER", "gemini").strip().lower()
    primary_model = os.getenv("PRIMARY_MODEL", "").strip() or _default_model_for(primary_name)
    primary_key = _resolve_api_key(primary_name)
    if primary_key:
        specs.append(ProviderSpec(name=primary_name, model=primary_model, api_key=primary_key))

    fallback_name = os.getenv("FALLBACK_PROVIDER", "groq").strip().lower()
    fallback_model = os.getenv("FALLBACK_MODEL", "").strip() or _default_model_for(fallback_name)
    fallback_key = _resolve_api_key(fallback_name)
    if fallback_key and (fallback_name != primary_name or fallback_model != primary_model):
        specs.append(ProviderSpec(name=fallback_name, model=fallback_model, api_key=fallback_key))

    return specs


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _parse_extraction_json(raw_text: str) -> LLMExtractionResult:
    cleaned = _strip_json_fences(raw_text)
    data = json.loads(cleaned)
    return LLMExtractionResult.model_validate(data)


async def _call_gemini(
    client: httpx.AsyncClient,
    spec: ProviderSpec,
    user_prompt: str,
) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{spec.model}:generateContent?key={spec.api_key}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    resp = await client.post(url, json=payload)
    resp.raise_for_status()
    body = resp.json()
    candidates = body.get("candidates") or []
    if not candidates:
        raise LLMProviderError("Gemini returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise LLMProviderError("Gemini returned empty response text.")
    return text


async def _call_openai_compatible(
    client: httpx.AsyncClient,
    base_url: str,
    spec: ProviderSpec,
    user_prompt: str,
    extra_headers: dict[str, str] | None = None,
    extra_payload: dict | None = None,
    use_response_format: bool = True,
) -> str:
    headers = {
        "Authorization": f"Bearer {spec.api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    payload: dict = {
        "model": spec.model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_response_format:
        payload["response_format"] = {"type": "json_object"}
    if extra_payload:
        payload.update(extra_payload)

    resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
    resp.raise_for_status()
    body = resp.json()
    choices = body.get("choices") or []
    if not choices:
        raise LLMProviderError(f"{spec.name} returned no choices.")
    content = (choices[0].get("message") or {}).get("content", "").strip()
    if not content:
        raise LLMProviderError(f"{spec.name} returned empty content.")
    return content


async def _invoke_provider(
    client: httpx.AsyncClient,
    spec: ProviderSpec,
    user_prompt: str,
) -> str:
    if spec.name == "gemini":
        return await _call_gemini(client, spec, user_prompt)
    if spec.name == "groq":
        return await _call_openai_compatible(
            client, "https://api.groq.com/openai/v1", spec, user_prompt
        )
    if spec.name == "openrouter":
        return await _call_openai_compatible(
            client,
            "https://openrouter.ai/api/v1",
            spec,
            user_prompt,
            extra_headers={"X-Title": "BriefReady"},
            extra_payload={"reasoning": {"enabled": False}, "max_tokens": 1600},
            use_response_format=False,
        )
    raise LLMProviderError(f"Unsupported provider: {spec.name}")


async def extract_brief_components(request_text: str) -> ExtractionMeta:
    """Call Primary provider (and Fallback once on failure) to get structured JSON."""
    providers = get_configured_providers()
    if not providers:
        raise LLMConfigError(
            "Server LLM API keys are not configured. Set GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY."
        )

    timeout = _get_timeout_seconds()
    user_prompt = build_user_prompt(request_text)
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        for idx, spec in enumerate(providers):
            used_fallback = idx > 0
            repair_attempted = False
            started = time.perf_counter()
            try:
                raw_text = await asyncio.wait_for(
                    _invoke_provider(client, spec, user_prompt),
                    timeout=timeout,
                )
                try:
                    extraction = _parse_extraction_json(raw_text)
                except (json.JSONDecodeError, ValidationError) as parse_err:
                    # Single targeted JSON repair pass on malformed response
                    repair_attempted = True
                    logger.warning(
                        "Malformed JSON from %s (%s); attempting 1 repair call: %s",
                        spec.name,
                        spec.model,
                        parse_err,
                    )
                    repair_prompt = build_repair_prompt(raw_text, str(parse_err))
                    repaired_text = await asyncio.wait_for(
                        _invoke_provider(client, spec, repair_prompt),
                        timeout=timeout,
                    )
                    extraction = _parse_extraction_json(repaired_text)

                latency_ms = int((time.perf_counter() - started) * 1000)
                return ExtractionMeta(
                    extraction=extraction,
                    provider=spec.name,
                    model=spec.model,
                    latency_ms=latency_ms,
                    used_fallback=used_fallback,
                    repair_attempted=repair_attempted,
                )
            except Exception as exc:  # noqa: BLE001 — log and fail over cleanly to fallback provider
                err_msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                logger.warning("Provider %s (%s) failed: %s", spec.name, spec.model, err_msg)
                errors.append(f"{spec.name}: {err_msg}")

    raise LLMProviderError(
        "Extraction providers failed or returned invalid structured output. "
        + " | ".join(errors)
    )

"""Vercel Python FastAPI entrypoint (keep ONLY this .py file inside api/)."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

# Ensure repo root is importable when executed as a Vercel serverless function
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

load_dotenv(_ROOT_DIR / ".env")

from backend.auditor import build_verified_response  # noqa: E402
from backend.llm_client import (  # noqa: E402
    LLMConfigError,
    LLMProviderError,
    extract_brief_components,
    get_configured_providers,
)
from backend.schemas import AnalyzeRequest, AnalyzeResponse  # noqa: E402
from backend.verifier import verify_extraction  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="BriefReady API",
    description="Evidence-backed requirement verification and deterministic quote gate.",
    version="0.2.0",
)


@app.get("/api/health")
async def health_check() -> dict:
    providers = get_configured_providers()
    return {
        "status": "ok",
        "providers_configured": [
            {"provider": p.name, "model": p.model} for p in providers
        ],
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_request(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Extract, deterministically verify quotes, audit 6 pillars, and return brief."""
    try:
        meta = await extract_brief_components(payload.request_text)
    except LLMConfigError as exc:
        logger.error("Configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMProviderError as exc:
        logger.error("Provider failure: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=(
                "Analysis could not be completed reliably right now. "
                "No brief was fabricated. Please retry in a moment."
            ),
        ) from exc

    outcome = verify_extraction(payload.request_text, meta.extraction)
    return build_verified_response(
        source_text=payload.request_text,
        extraction=meta.extraction,
        outcome=outcome,
        provider=meta.provider,
        model=meta.model,
        latency_ms=meta.latency_ms,
        used_fallback=meta.used_fallback,
        repair_attempted=meta.repair_attempted,
    )

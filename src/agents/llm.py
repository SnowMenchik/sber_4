"""GigaChat transport with explicit offline mode. No secrets or prompt text in logs."""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResult:
    text: str
    latency_ms: float
    tokens: int | None
    model: str


class LLMError(RuntimeError):
    pass


def _setting(name: str, default: str = "") -> str:
    # Environment takes precedence over local .env. Never execute .env as code.
    if name in os.environ:
        return os.environ[name]
    path = Path(__file__).resolve().parents[2] / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip() == name:
                return value.strip().strip('"').strip("'")
    return default


def _mock(payload: dict) -> dict:
    if "checks" in payload:
        return {"claims": [{"claim": c["claim"], "supported": c.get("mock_supported", True),
                            "evidence": c["evidence"] if c.get("mock_supported", True) else ""}
                           for c in payload["checks"]]}
    return {"summary": {"declined": "По заявке принято решение об отказе.",
                        "approved": "По заявке принято решение об одобрении."}[payload["verdict"]],
            "reasons": [{"title": r["category"], "text": "Этот фактор " +
                         ("повысил" if r["direction"] == "increases_risk" else "снизил") +
                         " оценку кредитного риска."} for r in payload["reasons"]], "advice": ""}


def _real(system: str, payload: dict, model: str, temperature: float, max_tokens: int) -> tuple:
    # Legacy 0.1 SDK API, pin compatible version with team lead.
    from gigachat import GigaChat
    from gigachat.models import Chat, Messages, MessagesRole

    credentials = _setting("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise LLMError("missing credentials")
    options = dict(credentials=credentials, scope=_setting("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
                   model=model, timeout=10.0, verify_ssl_certs=True)
    ca = _setting("GIGACHAT_CA_BUNDLE_FILE")
    if ca:
        options["ca_bundle_file"] = ca
    with GigaChat(**options) as client:
        result = client.chat(Chat(messages=[Messages(role=MessagesRole.SYSTEM, content=system),
                                           Messages(role=MessagesRole.USER, content=json.dumps(payload, ensure_ascii=False))],
                                  temperature=temperature, max_tokens=max_tokens))
    return result.choices[0].message.content, getattr(result.usage, "total_tokens", None), result.model or model


def call_llm(system: str, payload: dict, *, trace_id: str, prompt_version: str,
             temperature: float = 0.1, max_tokens: int = 1000) -> LLMResult:
    mock = _setting("MOCK_LLM") == "1"
    model = "MOCK" if mock else _setting("GIGACHAT_MODEL", "GigaChat")
    started = time.monotonic()
    for attempt in (1, 2):
        try:
            if mock:
                text, tokens, actual = json.dumps(_mock(payload), ensure_ascii=False), None, model
            else:
                text, tokens, actual = _real(system, payload, model, temperature, max_tokens)
            result = LLMResult(text, (time.monotonic() - started) * 1000, tokens, actual)
            logger.info("trace_id=%s prompt_version=%s model=%s tokens=%s latency_ms=%.2f attempt=%d status=ok",
                        trace_id, prompt_version, actual, tokens, result.latency_ms, attempt)
            return result
        except Exception as exc:
            logger.warning("trace_id=%s prompt_version=%s model=%s tokens=unknown attempt=%d status=error type=%s",
                           trace_id, prompt_version, model, attempt, type(exc).__name__)
    raise LLMError("LLM request failed after retry") from None

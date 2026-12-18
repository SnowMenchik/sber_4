"""Клиент REST API для интерфейса (задача T5-20).

Единственное место, где Streamlit ходит в backend (http://127.0.0.1:8000). Адрес — переменная окружения
API_URL (её наследует scripts/run_site.py; вручную: set API_URL=http://127.0.0.1:8000).
Только стандартная библиотека (urllib) — дополнительных зависимостей нет.

Правило раскрытия: клиентские экраны показывают только то, что вернул API без флага expert. Вероятности
и SHAP-вклады приходят отдельным блоком `expert` и только при expert=True (в UI — ?expert=1, T1-15).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(
    os.environ.get("API_TIMEOUT", "90")
)  # настоящий LLM: три узла по 5–20 с


class ApiError(Exception):
    """HTTP-ошибка API (status 0 — сервер недоступен)."""

    def __init__(self, status: int, detail: Any):
        self.status = status
        self.detail = detail
        super().__init__(f"HTTP {status}: {detail}")


def _call(
    method: str, path: str, body: dict[str, Any] | None = None, timeout: float = TIMEOUT
) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        API_URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode("utf-8")).get("detail")
        except Exception:  # noqa: BLE001
            detail = e.reason
        raise ApiError(e.code, detail) from e
    except urllib.error.URLError as e:
        raise ApiError(0, f"API не отвечает на {API_URL} ({e.reason})") from e
    except TimeoutError:
        raise ApiError(
            0, f"API не ответил за {timeout:.0f} с ({API_URL}{path})"
        ) from None


def health() -> dict[str, Any]:
    return _call("GET", "/api/health", timeout=3)


def metrics() -> dict[str, Any]:
    return _call("GET", "/api/metrics", timeout=10)


def features() -> dict[str, Any]:
    return _call("GET", "/api/features", timeout=10)


def demo_applications() -> dict[str, Any]:
    return _call("GET", "/api/demo/applications", timeout=10)


def demo_application(app_id: int) -> dict[str, Any]:
    return _call("GET", f"/api/demo/application?app_id={int(app_id)}", timeout=10)


def run_application(
    application: dict[str, Any], question: str | None = None, expert: bool | None = None
) -> dict[str, Any]:
    return _call(
        "POST",
        "/api/application",
        {
            "application": application,
            "question": question or None,
            "expert": expert_mode() if expert is None else expert,
        },
    )


def ask(trace_id: str, question: str, expert: bool | None = None) -> dict[str, Any]:
    return _call(
        "POST",
        "/api/question",
        {
            "trace_id": trace_id,
            "question": question,
            "expert": expert_mode() if expert is None else expert,
        },
    )


def trace(trace_id: str) -> list[dict[str, Any]]:
    return _call("GET", f"/api/trace/{trace_id}", timeout=10)


def expert_mode() -> bool:
    """Экспертный режим: ?expert=1 в адресе или галочка на странице «Настройки» (T1-15)."""
    try:
        if st.session_state.get("expert"):
            return True
        return str(st.query_params.get("expert", "")) == "1"
    except Exception:  # noqa: BLE001 — вне Streamlit (тесты) считаем клиентским режимом
        return False


def friendly(err: ApiError) -> str:
    """Человеческое описание ошибки для экрана."""
    if err.status == 0:
        return (
            f"{err.detail}. Запустите сайт одной командой: python scripts/run_site.py"
        )
    if err.status == 503 and isinstance(err.detail, dict):
        errs = "; ".join(str(x) for x in err.detail.get("errors", []))
        return f"Ядро не смогло обработать заявку. {errs}"
    if err.status == 404 and isinstance(err.detail, dict):
        return str(err.detail.get("message", err.detail))
    detail = (
        err.detail.get("message", err.detail)
        if isinstance(err.detail, dict)
        else err.detail
    )
    return f"API: {detail}"


def llm_mode_text(m: dict[str, Any]) -> str:
    """Как работают LLM-узлы — по /api/metrics."""
    env = m.get("env", {})
    if m.get("cache", {}).get("enabled"):
        return "кэш DEMO_CACHE"
    if str(env.get("MOCK_LLM", "")) == "1":
        return "MOCK (заглушки)"
    return "настоящая LLM (GigaChat)"


def status_line() -> str:
    """Строка состояния для сайдбара: модель, узлы, режим LLM."""
    try:
        m = metrics()
    except ApiError:
        return f"API недоступен · {API_URL} · python scripts/run_site.py"
    nodes = m.get("nodes", {})
    real = sum(1 for v in nodes.values() if v not in ("stub",))
    model = (m.get("model") or {}).get("version") or m.get("backend", "?")
    return f"Модель: {model} · узлы настоящие: {real}/{len(nodes)} · LLM: {llm_mode_text(m)}"

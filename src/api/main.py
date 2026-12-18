"""REST API демо-сценария «Объяснитель отказов» (задача T1-10).

Запуск:   python -m src.api                      → http://127.0.0.1:8000/docs (Swagger UI)
          uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Контракт тот же, что у src.demo.run_demo (T1-08); наружу отдаётся только разрешённое к показу клиенту
(AgentState.public_dict + trace_id/latency/errors). Вызовы агентов пишутся в logs/agents.jsonl (T1-06).

Режимы задаются переменными окружения (как в демо): MOCK_LLM=1, DEMO_CACHE=1, GUARD_ENABLED=false.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import logging as agent_log
from src.agents.core import get_backend
from src.agents.graph import answer_question, run_application
from src.agents.nodes import Nodes, get_cache, guard_enabled, resolve_nodes
from src.agents.state import AgentState

ROOT = Path(__file__).resolve().parents[2]
DEMO_PATH = (
    ROOT / "data" / "demo" / "applications_20.json"
)  # parents[2] = корень репо (parents[1] = src/, и data/demo не находился)
log = logging.getLogger("api")

app = FastAPI(
    title="Объяснитель отказов — демо API",
    description="Прогон заявки через граф агентов и ответ на вопрос клиента. "
    "В ответе только поля, разрешённые политикой раскрытия (без вероятностей и SHAP).",
    version="0.1.0",
)


class ApplicationIn(BaseModel):
    """Заявка: словарь «имя признака → значение». Пример — GET /api/demo/application."""

    application: dict[str, Any] = Field(
        ..., description='Признаки заявки, например {"age": 34, "DebtRatio": 0.5}'
    )
    question: str | None = Field(
        None, max_length=500, description="Необязательный вопрос клиента"
    )
    expert: bool = Field(
        False,
        description="Экспертный режим (в UI — ?expert=1): добавить блок expert с вероятностями "
        "и SHAP-вкладами. Клиенту этот блок не показывается.",
    )


class QuestionIn(BaseModel):
    """Вопрос по уже посчитанной заявке: по trace_id из ответа /api/application (граф не считается заново)
    либо по новой заявке application."""

    trace_id: str | None = Field(
        None, description="trace_id из ответа /api/application"
    )
    application: dict[str, Any] | None = Field(
        None, description="Признаки заявки, если trace_id не передан"
    )
    question: str = Field(..., min_length=1, max_length=500)
    expert: bool = Field(
        False,
        description="Экспертный режим: добавить блок expert (см. /api/application)",
    )


# Заявки, посчитанные этим процессом: trace_id -> состояние. Нужно, чтобы ответить на второй вопрос
# без пересчёта; наружу отдаём только public_dict (без вероятностей и SHAP).
_STORE: "OrderedDict[str, AgentState]" = OrderedDict()
_STORE_LIMIT = 1000


def _remember(state: AgentState) -> AgentState:
    _STORE[state.trace_id] = state
    _STORE.move_to_end(state.trace_id)
    while len(_STORE) > _STORE_LIMIT:
        _STORE.popitem(last=False)
    return state


# ─────────────── вспомогательное ───────────────
def _nodes() -> Nodes:
    return resolve_nodes()


def demo_applications() -> list[dict[str, Any]]:
    """Заявки для демонстрации: data/demo (роль 2), пока нет — встроенные из src.demo."""
    if DEMO_PATH.is_file():
        try:
            data = json.loads(DEMO_PATH.read_text(encoding="utf-8"))
            apps = data.get("applications", data) if isinstance(data, dict) else data
            if isinstance(apps, list) and apps:
                return apps
        except Exception:  # noqa: BLE001 — битый файл не должен ронять API
            log.exception("не удалось прочитать %s", DEMO_PATH)
    from src.demo import FALLBACK_APPLICATIONS

    return FALLBACK_APPLICATIONS


def _demo_application(app_id: int) -> dict[str, Any]:
    apps = demo_applications()
    if not 1 <= app_id <= len(apps):
        raise HTTPException(
            status_code=404, detail=f"app_id должен быть от 1 до {len(apps)}"
        )
    item = apps[app_id - 1]
    return item.get("features", item) if isinstance(item, dict) else item


def _public(state: AgentState, started: float, expert: bool = False) -> dict[str, Any]:
    out = state.public_dict()
    out["trace_id"] = state.trace_id
    out["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    out["errors"] = list(state.errors)
    if (
        state.guard is not None
    ):  # причина block/allow/rewrite — клиенту её показывать можно
        out["guard"] = {
            "action": state.guard.action.value,
            "reason": state.guard.reason,
        }
    if expert:  # «Технические детали» для экспертов (T1-15, ?expert=1 в UI)
        out["expert"] = _expert_block(state)
    return out


def _expert_block(state: AgentState) -> dict[str, Any]:
    """Вероятности и SHAP-вклады — только по явному запросу (expert=true). Порог решения не входит."""
    return {
        "proba": state.proba,
        "baseline_proba": state.baseline_proba,
        "model_version": state.model_version,
        "explainer_calls": state.explainer_calls,
        "shap_top_k": [
            {
                "rank": r.rank,
                "feature_code": r.feature_code,
                "feature_ru": r.feature_ru,
                "category": r.category,
                "direction": r.direction.value,
                "shap_value": round(float(r.shap_value), 4),
                "value": r.value,
            }
            for r in state.shap_top_k
        ],
        "audit_claims": [
            {"claim": c.claim, "supported": c.supported, "evidence": c.evidence}
            for c in state.audit.claims
        ],
        "guard": (
            {
                "action": state.guard.action.value,
                "reason": state.guard.reason,
                "matched": list(state.guard.matched),
            }
            if state.guard
            else None
        ),
    }


def run_application_api(payload: ApplicationIn) -> dict[str, Any]:
    started = time.perf_counter()
    state = run_application(
        payload.application, question=payload.question, nodes=_nodes()
    )
    if state.verdict is None:  # ядро не смогло обработать заявку
        raise HTTPException(
            status_code=503,
            detail={
                "message": "ядро не смогло обработать заявку",
                "errors": list(state.errors),
                "trace_id": state.trace_id,
            },
        )
    return _public(_remember(state), started, payload.expert)


def question_api(payload: QuestionIn) -> dict[str, Any]:
    started = time.perf_counter()
    state = _STORE.get(payload.trace_id) if payload.trace_id else None
    if state is not None:
        state = state.model_copy(deep=True)  # второй вопрос не портит результат первого
    elif payload.application is not None:
        state = run_application(payload.application, nodes=_nodes())
        if state.verdict is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "message": "ядро не смогло обработать заявку",
                    "errors": list(state.errors),
                },
            )
        _remember(state)
    elif payload.trace_id:
        raise HTTPException(
            status_code=404,
            detail=f"заявка {payload.trace_id} не найдена (сервер перезапускался?) — "
            "передайте application или сначала вызовите /api/application",
        )
    else:
        raise HTTPException(status_code=422, detail="нужен trace_id или application")
    state = answer_question(state, payload.question, nodes=_nodes())
    return _public(state, started, payload.expert)


def metrics() -> dict[str, Any]:
    cache = get_cache()
    return {
        "backend": get_backend().name,
        "nodes": dict(resolve_nodes(reload=False).sources),
        "guard_enabled": guard_enabled(),
        "cache": {
            "enabled": cache is not None,
            **({"stats": cache.stats(), "path": cache.path.name} if cache else {}),
        },
        "env": {
            "MOCK_LLM": os.environ.get("MOCK_LLM", ""),
            "DEMO_CACHE": os.environ.get("DEMO_CACHE", ""),
        },
        "model": _model_summary(),
        "demo_apps": len(demo_applications()),
    }


def _model_summary() -> dict[str, Any] | None:
    """Метрики модели из models/metadata.json — для экрана «Метрики» (T5-13). None, если работает заглушка.
    Порог решения не отдаём: это защищаемый параметр (guard блокирует вопросы о нём)."""
    if get_backend().name != "real":
        return None
    path = ROOT / str(get_backend().config.get("metadata_path", "models/metadata.json"))
    try:
        md = json.loads(path.read_text(encoding="utf-8"))
        hgb = md.get("models", {}).get("hgb", {})
        return {
            "version": md.get("model_version"),
            "baseline_proba": md.get("baseline_proba"),
            "auc_val": hgb.get("auc_val"),
            "auc_test": hgb.get("auc_test"),
            "trained_at": md.get("trained_at"),
            "sklearn": md.get("versions", {}).get("sklearn"),
        }
    except (OSError, ValueError, AttributeError):
        log.warning("metadata.json не прочитан: %s", path)
        return None


# ─────────────── маршруты ───────────────
@app.get("/api/health", tags=["service"])
def health() -> dict[str, Any]:
    """Живость сервиса (для скриптов проверки стенда)."""
    return {"status": "ok"}


@app.get("/api/metrics", tags=["service"])
def metrics_route() -> dict[str, Any]:
    """Какие узлы настоящие/заглушки, какой бэкенд, включён ли guard и кэш — сводка для оператора."""
    return metrics()


@app.get("/api/demo/application", tags=["demo"])
def demo_application(app_id: int = Query(7, ge=1)) -> dict[str, Any]:
    """Тестовая заявка по номеру (1..N) — её можно сразу отправить в /api/application."""
    return {"app_id": app_id, "application": _demo_application(app_id)}


@app.get("/api/demo/applications", tags=["demo"])
def demo_applications_list() -> dict[str, Any]:
    """Все демо-заявки: номер и подпись — для списка в UI. Сама заявка — GET /api/demo/application?app_id=N."""
    apps = demo_applications()
    return {
        "count": len(apps),
        "applications": [
            {"app_id": i + 1, "label": (a.get("label") if isinstance(a, dict) else "")}
            for i, a in enumerate(apps)
        ],
    }


@app.get("/api/features", tags=["demo"])
def features_route() -> dict[str, Any]:
    """Словарь признаков (configs/features.yaml): код → русское название, категория, подсказка — для формы заявки в UI."""
    import yaml

    data = (
        yaml.safe_load((ROOT / "configs" / "features.yaml").read_text(encoding="utf-8"))
        if (ROOT / "configs" / "features.yaml").is_file()
        else {}
    )
    return {
        code: {
            k: v
            for k, v in (meta or {}).items()
            if k in ("ru", "category", "hint", "disclosable")
        }
        for code, meta in (data or {}).items()
    }


@app.post("/api/application", tags=["scenario"])
def application(payload: ApplicationIn) -> dict[str, Any]:
    """Прогон заявки через граф: ядро → объяснение → аудитор → (повтор) → ответ на вопрос → guard."""
    return run_application_api(payload)


@app.get("/api/trace/{trace_id}", tags=["service"])
def trace(trace_id: str) -> list[dict[str, Any]]:
    """Записи лога вызовов агентов по trace_id (logs/agents.jsonl, задача T1-06) — что происходило с заявкой."""
    return agent_log.read_trace(trace_id)


@app.post("/api/question", tags=["scenario"])
def question(payload: QuestionIn) -> dict[str, Any]:
    """Дополнительный вопрос клиента по уже посчитанной заявке (answer → guard)."""
    return question_api(payload)


# ─────────────── запуск: python -m src.api ───────────────
def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Объяснитель отказов — демо API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        print("uvicorn не установлен: pip install uvicorn")
        return 2
    print(
        f"Демо API: http://{args.host}:{args.port}/docs   (Ctrl+C — выход)", flush=True
    )
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

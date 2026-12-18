"""Узел `core` графа: заявка → скоринг-модель → SHAP-причины → состояние.

Это детерминированная часть системы (никакого LLM). Узел не знает, какая за ним стоит модель:
он обращается к «бэкенду» — объекту с методом explain_application(application) -> результат
с полями proba, decision, baseline_proba, model_version, reasons.

Бэкенды:
  * RealBackend — настоящая модель роли 2: src.xai.shap_explainer.explain_application (T2-06);
  * StubBackend  — детерминированная заглушка (src/agents/stubs.py), пока модель не готова.
Какой использовать — configs/model.yaml, ключ `backend`: auto | real | stub.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src import logging as agent_log
from src.agents.state import AgentState, Direction, ShapReason, Verdict
from src.agents.stubs import stub_explain

log = logging.getLogger("agents.core")

DEFAULT_CONFIG: dict[str, Any] = {
    "model_path": "models/model.joblib",
    "metadata_path": "models/metadata.json",
    "decision_threshold": 0.5,
    "top_k": 3,
    "backend": "auto",
    "baseline_proba": 0.067,
}

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "model.yaml"


class CoreError(RuntimeError):
    """Ядро не смогло получить решение: заявка некорректна или модель недоступна."""


@dataclass
class CoreResult:
    """Что возвращает бэкенд. Контракт для роли 2 (T2-06): верните объект с такими полями."""

    proba: float
    decision: Verdict
    baseline_proba: float
    model_version: str
    reasons: list[dict[str, Any]]      # [{feature_code, feature_ru, category, direction, shap_value, value}]


class Backend(Protocol):
    name: str

    def explain_application(self, application: dict[str, Any]) -> CoreResult: ...


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Читает configs/model.yaml; при отсутствии файла или модуля yaml возвращает значения по умолчанию."""
    cfg = dict(DEFAULT_CONFIG)
    p = Path(path) if path else CONFIG_PATH
    if not p.exists():
        log.warning("config %s не найден — использую значения по умолчанию", p)
        return cfg
    try:
        import yaml  # PyYAML
    except ImportError:
        log.warning("PyYAML не установлен — использую значения по умолчанию")
        return cfg
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    cfg.update({k: v for k, v in data.items() if k in cfg})
    return cfg


class StubBackend:
    name = "stub"

    def __init__(self, top_k: int = 3, threshold: float = 0.5, baseline_proba: float = 0.067):
        self.top_k, self.threshold, self.baseline_proba = top_k, threshold, baseline_proba

    def explain_application(self, application: dict[str, Any]) -> CoreResult:
        r = stub_explain(application, top_k=self.top_k, threshold=self.threshold,
                         baseline_proba=self.baseline_proba)
        return CoreResult(
            proba=r.proba, decision=r.decision, baseline_proba=r.baseline_proba,
            model_version=r.model_version,
            reasons=[{
                "feature_code": x.feature_code, "feature_ru": x.feature_ru, "category": x.category,
                "direction": x.direction, "shap_value": x.shap_value, "value": x.value,
            } for x in r.reasons],
        )


class RealBackend:
    """Настоящая модель роли 2. Импортируется лениво, чтобы не требовать src.xai до его появления."""

    name = "real"

    def __init__(self, config: dict[str, Any]):
        self.config = config
        try:
            from src.xai.shap_explainer import explain_application  # noqa: WPS433
        except ImportError as e:
            raise CoreError("src.xai.shap_explainer ещё не готов (T2-06) — переключите backend: stub") from e
        self._explain = explain_application

    def explain_application(self, application: dict[str, Any]) -> CoreResult:
        r = self._explain(application)
        # допускаем как CoreResult, так и объект с теми же атрибутами (duck typing)
        reasons = []
        for x in getattr(r, "reasons", []):
            d = x if isinstance(x, dict) else {
                "feature_code": x.feature_code, "feature_ru": x.feature_ru, "category": x.category,
                "direction": x.direction, "shap_value": x.shap_value, "value": getattr(x, "value", None),
            }
            reasons.append(d)
        return CoreResult(proba=float(r.proba), decision=Verdict(r.decision),
                          baseline_proba=float(getattr(r, "baseline_proba", 0.0)),
                          model_version=str(getattr(r, "model_version", "real")),
                          reasons=reasons)


_BACKEND: Backend | None = None


def get_backend(config: dict[str, Any] | None = None, reload: bool = False) -> Backend:
    """Возвращает бэкенд согласно конфигу. Кэшируется: модель загружается один раз на процесс."""
    global _BACKEND
    if _BACKEND is not None and not reload:
        return _BACKEND
    cfg = {**DEFAULT_CONFIG, **(config if config is not None else load_config())}   # частичный конфиг дополняем умолчаниями
    mode = str(cfg.get("backend", "auto")).lower()
    if mode == "stub":
        _BACKEND = StubBackend(top_k=int(cfg["top_k"]), threshold=float(cfg["decision_threshold"]),
                               baseline_proba=float(cfg["baseline_proba"]))
        return _BACKEND
    try:
        _BACKEND = RealBackend(cfg)
    except CoreError:
        if mode == "real":
            raise
        log.warning("настоящая модель недоступна — работаю на заглушке")
        _BACKEND = StubBackend(top_k=int(cfg["top_k"]), threshold=float(cfg["decision_threshold"]),
                               baseline_proba=float(cfg["baseline_proba"]))
    return _BACKEND


def _to_shap_reasons(reasons: list[dict[str, Any]], top_k: int) -> list[ShapReason]:
    out: list[ShapReason] = []
    for i, r in enumerate(sorted(reasons, key=lambda d: -abs(float(d.get("shap_value", 0.0))))[:top_k], start=1):
        direction = r["direction"]
        if not isinstance(direction, Direction):
            direction = Direction(str(direction).replace("Direction.", ""))
        out.append(ShapReason(rank=i, feature_code=str(r["feature_code"]), feature_ru=str(r["feature_ru"]),
                              category=str(r["category"]), direction=direction,
                              shap_value=float(r["shap_value"]), value=r.get("value")))
    return out


def core_node(state: AgentState | dict[str, Any]) -> dict[str, Any]:
    """Узел графа. Возвращает частичное обновление состояния (LangGraph сливает его сам)."""
    s = state if isinstance(state, AgentState) else AgentState(**state)
    backend = get_backend()
    started = time.perf_counter()
    try:
        result = backend.explain_application(s.application)
    except Exception as e:  # noqa: BLE001 — любая ошибка ядра останавливает граф, но видна в логе
        log.exception("core: не удалось получить решение, trace_id=%s", s.trace_id)
        agent_log.log_agent_call(s.trace_id, "core", model=backend.name, latency_ms=(time.perf_counter() - started) * 1000,
                                 input={"features": sorted(s.application.keys())}, output={"error": str(e)}, source="error")
        raise CoreError(f"ядро не смогло обработать заявку: {e}") from e

    top_k = int(load_config().get("top_k", 3))
    update = {
        "verdict": result.decision,
        "proba": result.proba,
        "baseline_proba": result.baseline_proba,
        "model_version": f"{backend.name}:{result.model_version}",
        "shap_top_k": _to_shap_reasons(result.reasons, top_k),
    }
    # T1-06: значения признаков в лог не пишем — только имена и итог (вердикт, proba для экспертов)
    agent_log.log_agent_call(s.trace_id, "core", model=update["model_version"],
                             latency_ms=(time.perf_counter() - started) * 1000, source=backend.name,
                             input={"features": sorted(s.application.keys())},
                             output={"verdict": result.decision.value, "proba": round(result.proba, 4),
                                     "top_k": [r.category for r in update["shap_top_k"]]})
    return update

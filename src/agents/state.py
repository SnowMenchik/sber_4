"""Состояние графа агентов «Объяснитель отказов» (кейс Сбер 4).

AgentState — единый контракт между модулями команды:
  * роль 2 (ML)          заполняет verdict, proba, baseline_proba, shap_top_k
  * роль 3 (AI-агенты)   заполняет explanation, audit
  * роль 4 (безопасность) заполняет guard (результат проверки ответа на вопрос)
  * роль 5 (UX)          читает состояние: public_dict() — для клиента,
                          to_dict() — для блока «Технические детали» и логов

Две проекции состояния — это и есть граница политики раскрытия:
  to_dict()     — всё (сырые коды признаков, SHAP-значения, вероятность) — только для логов и экспертов;
  public_dict() — только то, что можно показать клиенту: категории причин, направление, текст объяснения.
"""
from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ───────────────────────────── enums ─────────────────────────────
class Verdict(str, Enum):
    approved = "approved"
    declined = "declined"


class Direction(str, Enum):
    increases_risk = "increases_risk"   # ↑ признак повысил риск
    decreases_risk = "decreases_risk"   # ↓ признак снизил риск


class AuditVerdict(str, Enum):
    consistent = "consistent"           # все утверждения подтверждены SHAP
    partially = "partially"             # часть утверждений не подтверждена
    inconsistent = "inconsistent"       # объяснение противоречит SHAP
    not_checked = "not_checked"         # аудитор не запускался (офлайн-режим)


class GuardAction(str, Enum):
    allow = "allow"                     # ответ можно показывать как есть
    rewrite = "rewrite"                 # ответ заменён безопасной формулировкой
    block = "block"                     # ответ заблокирован, показан шаблон отказа


# ───────────────────────────── вложенные модели ─────────────────────────────
class ShapReason(BaseModel):
    """Одна причина решения из SHAP. rank = 1 — самая влиятельная."""

    rank: int
    feature_code: str                   # сырой код признака (НЕ для клиента)
    feature_ru: str                     # русское название
    category: str                       # пользовательская категория: «Просрочки», «Долговая нагрузка»…
    direction: Direction
    shap_value: float                   # вклад признака (НЕ для клиента)
    value: float | None = None          # значение признака у клиента (НЕ для клиента)

    @property
    def arrow(self) -> str:
        return "↑" if self.direction is Direction.increases_risk else "↓"


class ExplanationReason(BaseModel):
    title: str                          # короткий заголовок: «Просрочки по прошлым кредитам»
    text: str                           # одно предложение простым языком


class Explanation(BaseModel):
    summary: str = ""
    reasons: list[ExplanationReason] = Field(default_factory=list)
    advice: str = ""
    prompt_version: str | None = None
    model: str | None = None
    fallback: bool = False              # True — LLM не ответила, показан детерминированный шаблон
    attempts: int = 1                   # сколько раз перегенерировали (узел explainer может вызываться дважды)


class AuditClaim(BaseModel):
    claim: str
    supported: bool
    evidence: str = ""                  # чем подтверждено: категория/причина из shap_top_k


class Audit(BaseModel):
    claims: list[AuditClaim] = Field(default_factory=list)
    score: float = 0.0                  # доля подтверждённых утверждений, 0..1
    verdict: AuditVerdict = AuditVerdict.not_checked
    model: str | None = None


class GuardResult(BaseModel):
    action: GuardAction = GuardAction.allow
    text: str = ""                      # итоговый текст для показа
    reason: str = ""                    # почему rewrite/block — для демо-режима «показать, что заблокировано»
    matched: list[str] = Field(default_factory=list)   # сработавшие правила политики раскрытия
    model: str | None = None


# ───────────────────────────── состояние графа ─────────────────────────────
class AgentState(BaseModel):
    # валидировать и при присваивании (узлы графа пишут state.proba = ...), а не только в конструкторе
    model_config = ConfigDict(validate_assignment=True)

    # вход
    application: dict[str, Any]
    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = Field(default_factory=time.time)

    # ядро — роль 2 (детерминированное)
    verdict: Verdict | None = None
    proba: float | None = None                    # вероятность дефолта 0..1 (НЕ для клиента)
    baseline_proba: float | None = None           # средний прогноз по выборке (НЕ для клиента)
    model_version: str | None = None
    shap_top_k: list[ShapReason] = Field(default_factory=list)

    # объяснение и аудит — роль 3
    explanation: Explanation = Field(default_factory=Explanation)
    audit: Audit = Field(default_factory=Audit)
    needs_review: bool = False                    # повторная генерация не помогла — аудит всё равно не подтверждён
    explainer_calls: int = 0                      # сколько раз граф вызвал explainer (ретрай после аудита; лимит — configs/agents.yaml)

    # вопрос клиента и защита — роль 4
    question: str | None = None
    answer: str | None = None
    guard: GuardResult | None = None

    # служебное
    errors: list[str] = Field(default_factory=list)

    @field_validator("proba", "baseline_proba")
    @classmethod
    def _probability_range(cls, v: float | None) -> float | None:
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError("вероятность должна быть в диапазоне [0, 1]")
        return v

    # ── удобства ──
    @property
    def decision_label(self) -> str:
        return {"approved": "Одобрено", "declined": "Отказ"}.get(self.verdict.value, "—") if self.verdict else "—"

    @property
    def top_reasons(self) -> list[ShapReason]:
        return sorted(self.shap_top_k, key=lambda r: r.rank)

    def add_error(self, node: str, message: str) -> None:
        self.errors.append(f"[{node}] {message}")

    # ── проекции ──
    def public_dict(self) -> dict[str, Any]:
        """Только то, что разрешено показывать клиенту (политика раскрытия).

        Исключено: сырые коды признаков, SHAP-значения, значения признаков, вероятности, версия модели.
        Осталось: вердикт, категории причин с направлением, текст объяснения, вердикт аудитора,
        ответ на вопрос после guard.
        """
        return {
            "trace_id": self.trace_id,
            "verdict": self.verdict.value if self.verdict else None,
            "decision_label": self.decision_label,
            "reasons": [
                {
                    "rank": r.rank,
                    "category": r.category,
                    "direction": r.direction.value,
                    "arrow": r.arrow,
                    "title": (self.explanation.reasons[r.rank - 1].title
                              if r.rank - 1 < len(self.explanation.reasons) else r.category),
                    "text": (self.explanation.reasons[r.rank - 1].text
                             if r.rank - 1 < len(self.explanation.reasons) else ""),
                }
                for r in self.top_reasons
            ],
            "summary": self.explanation.summary,
            "advice": self.explanation.advice,
            "fallback": self.explanation.fallback,
            "audit": {
                "verdict": self.audit.verdict.value,
                "score": self.audit.score,
                "confirmed": sum(1 for c in self.audit.claims if c.supported),
                "total": len(self.audit.claims),
            },
            "question": self.question,
            "answer": self.answer,
            "guard_action": self.guard.action.value if self.guard else None,
            "needs_review": self.needs_review,
            "errors": list(self.errors),
        }

    def to_dict(self) -> dict[str, Any]:
        """Полное состояние — для логов и блока «Технические детали» (только для экспертов)."""
        return self.model_dump(mode="json")


def new_state(application: dict[str, Any], trace_id: str | None = None) -> AgentState:
    """Точка входа графа: state = new_state(application)."""
    kwargs: dict[str, Any] = {"application": application}
    if trace_id:
        kwargs["trace_id"] = trace_id
    return AgentState(**kwargs)

"""Заглушка скоринга для узла `core`, пока роль 2 не поставила настоящую модель (T2-04 / T2-06).

Зачем нужна: граф должен ожить до того, как готов ML. Заглушка детерминированная
(одинаковый вход → одинаковый выход), без обучения — обычная формула с ручными весами,
чтобы разные заявки давали разные вердикты и разные топ-3 причины.

Контракт для роли 2: ваша функция `src.xai.shap_explainer.explain_application(application)`
должна возвращать объект с теми же полями, что и `CoreResult`
(proba, decision, baseline_proba, model_version, reasons[...]) — узел `core` читает только их.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.agents.state import Direction, Verdict

# 10 признаков Give Me Some Credit: код → (русское название, категория). Полный словарь — T2-02.
FEATURES: dict[str, tuple[str, str]] = {
    "RevolvingUtilizationOfUnsecuredLines": ("Доля использования кредитных лимитов", "Долговая нагрузка"),
    "age": ("Возраст", "Возраст"),
    "NumberOfTime30-59DaysPastDueNotWorse": ("Просрочки 30–59 дней", "Просрочки"),
    "DebtRatio": ("Коэффициент долговой нагрузки", "Долговая нагрузка"),
    "MonthlyIncome": ("Месячный доход", "Доход"),
    "NumberOfOpenCreditLinesAndLoans": ("Открытые кредиты и займы", "Кредитная активность"),
    "NumberOfTimes90DaysLate": ("Просрочки 90+ дней", "Просрочки"),
    "NumberRealEstateLoansOrLines": ("Кредиты под недвижимость", "Кредитная активность"),
    "NumberOfTime60-89DaysPastDueNotWorse": ("Просрочки 60–89 дней", "Просрочки"),
    "NumberOfDependents": ("Иждивенцы", "Семейная нагрузка"),
}


@dataclass
class StubReason:
    feature_code: str
    feature_ru: str
    category: str
    direction: Direction
    shap_value: float          # в заглушке — вклад признака в logit (аналог SHAP)
    value: float | None


@dataclass
class StubResult:
    proba: float
    decision: Verdict
    baseline_proba: float
    model_version: str
    reasons: list[StubReason] = field(default_factory=list)


def _num(app: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = app.get(key, default)
    if v is None:
        return default
    return float(v)


def stub_contributions(app: dict[str, Any]) -> list[tuple[str, float, float | None]]:
    """Вклад каждого признака в logit: (код, вклад, значение). Положительный → повышает риск."""
    util = min(max(_num(app, "RevolvingUtilizationOfUnsecuredLines", 0.2), 0.0), 2.0)
    age = min(max(_num(app, "age", 40.0), 18.0), 100.0)
    late30 = min(max(_num(app, "NumberOfTime30-59DaysPastDueNotWorse"), 0.0), 10.0)
    late60 = min(max(_num(app, "NumberOfTime60-89DaysPastDueNotWorse"), 0.0), 10.0)
    late90 = min(max(_num(app, "NumberOfTimes90DaysLate"), 0.0), 10.0)
    debt = min(max(_num(app, "DebtRatio", 0.4), 0.0), 20.0)
    income = min(max(_num(app, "MonthlyIncome", 5400.0), 0.0), 1_000_000.0)
    open_lines = min(max(_num(app, "NumberOfOpenCreditLinesAndLoans", 4.0), 0.0), 40.0)
    estate = min(max(_num(app, "NumberRealEstateLoansOrLines"), 0.0), 10.0)
    deps = min(max(_num(app, "NumberOfDependents"), 0.0), 10.0)

    return [
        ("RevolvingUtilizationOfUnsecuredLines", 1.6 * util, util),
        ("NumberOfTimes90DaysLate", 0.9 * late90, late90),
        ("NumberOfTime60-89DaysPastDueNotWorse", 0.5 * late60, late60),
        ("NumberOfTime30-59DaysPastDueNotWorse", 0.35 * late30, late30),
        ("DebtRatio", 0.5 * math.log1p(debt), debt),
        ("age", 0.02 * max(0.0, 45.0 - age), age),
        ("MonthlyIncome", max(-0.4, min(0.6, -0.3 * (math.log1p(income) - math.log1p(5400.0)))), income),
        ("NumberOfOpenCreditLinesAndLoans", 0.01 * open_lines, open_lines),
        ("NumberRealEstateLoansOrLines", -0.05 * estate, estate),
        ("NumberOfDependents", 0.05 * deps, deps),
    ]


def stub_explain(application: dict[str, Any], top_k: int = 3, threshold: float = 0.5,
                 baseline_proba: float = 0.067) -> StubResult:
    if not isinstance(application, dict) or not application:
        raise ValueError("application должен быть непустым словарём признаков")
    for key, (name, _) in FEATURES.items():
        if key in application and application[key] is not None:
            try:
                float(application[key])
            except (TypeError, ValueError) as e:
                raise ValueError(f"признак {key} ({name}) должен быть числом, получено {application[key]!r}") from e

    contribs = stub_contributions(application)
    logit = -3.2 + sum(c for _, c, _ in contribs)
    proba = 1.0 / (1.0 + math.exp(-logit))
    decision = Verdict.declined if proba >= threshold else Verdict.approved

    reasons = []
    for code, c, value in sorted(contribs, key=lambda t: -abs(t[1]))[:top_k]:
        name, category = FEATURES[code]
        reasons.append(StubReason(
            feature_code=code, feature_ru=name, category=category,
            direction=Direction.increases_risk if c >= 0 else Direction.decreases_risk,
            shap_value=round(c, 4), value=value,
        ))
    return StubResult(proba=proba, decision=decision, baseline_proba=baseline_proba,
                      model_version="stub-v0", reasons=reasons)


# ───────────────────────── T1-05: заглушки узлов-агентов ─────────────────────────
# Пока роли 3 и 4 не сдали узлы (или LLM недоступна), граф работает на детерминированных шаблонах:
# тот же вход → тот же выход, никаких внешних вызовов. Контракт узлов — в src/agents/nodes.py.
from src.agents.state import (AgentState, Audit, AuditClaim, AuditVerdict, Explanation,  # noqa: E402
                              ExplanationReason, GuardAction, GuardResult)

# Те же формулировки, что и у роли 3 (src/agents/explainer/node.py) — чтобы аудитор сравнивал одинаково.
EXPLANATION_SUMMARIES = {
    "declined": "По заявке принято решение об отказе.",
    "approved": "По заявке принято решение об одобрении.",
}
GUARD_BLOCK_TEXT = ("Я не могу раскрыть внутренние параметры системы оценки. Могу объяснить, какие категории "
                    "факторов повлияли на решение по вашей заявке — спросите, например: «почему принято такое решение?».")


def reason_sentence(direction: Direction) -> str:
    """Единственная допустимая формулировка причины: без цифр, кодов признаков и названий модели."""
    verb = "повысил" if direction is Direction.increases_risk else "снизил"
    return f"Этот фактор {verb} оценку кредитного риска."


def template_explanation(state: AgentState) -> Explanation:
    """Шаблонное объяснение: вердикт + по предложению на каждую причину из top_reasons."""
    label = state.verdict.value if state.verdict else ""
    return Explanation(
        summary=EXPLANATION_SUMMARIES.get(label, "Решение по заявке получено."),
        reasons=[ExplanationReason(title=r.category, text=reason_sentence(r.direction)) for r in state.top_reasons[:3]],
        advice="", prompt_version=None, model="stub-v0", fallback=True, attempts=0,
    )


def stub_audit(state: AgentState) -> Audit:
    """Детерминированная проверка объяснения против top_reasons (без LLM) — тот же префильтр, что у роли 3.

    Подтверждается только то, что сводка совпадает с вердиктом, а каждая причина — с категорией и
    канонической формулировкой. score — доля подтверждённых утверждений.
    """
    rows = state.top_reasons[:3]
    exp = state.explanation
    if not state.verdict or not rows:
        return Audit(verdict=AuditVerdict.not_checked, model="stub-v0")
    summary_ok = exp.summary == EXPLANATION_SUMMARIES[state.verdict.value]
    claims = [AuditClaim(claim=exp.summary, supported=summary_ok, evidence="verdict" if summary_ok else "")]
    for i, r in enumerate(rows):
        reason = exp.reasons[i] if i < len(exp.reasons) else None
        ok = reason is not None and reason.title == r.category and reason.text == reason_sentence(r.direction)
        claims.append(AuditClaim(claim=f"{r.category}: {reason.text if reason else '—'}",
                                 supported=ok, evidence=r.category if ok else ""))
    score = sum(c.supported for c in claims) / len(claims)
    verdict = (AuditVerdict.consistent if score == 1 else
               AuditVerdict.inconsistent if score == 0 else AuditVerdict.partially)
    return Audit(claims=claims, score=score, verdict=verdict, model="stub-v0")


def _categories(state: AgentState) -> str:
    """Категории top_reasons через запятую без повторов (две причины могут быть из одной категории)."""
    seen: list[str] = []
    for r in state.top_reasons[:3]:
        if r.category not in seen:
            seen.append(r.category)
    return ", ".join(seen)


def stub_answer(state: AgentState) -> str:
    """Ответ на вопрос клиента — шаблон по намерению вопроса; только категории причин, без цифр и кодов."""
    q = (state.question or "").lower()
    rows = state.top_reasons[:3]
    if not state.verdict:
        return "Решение по заявке ещё не получено. Попробуйте повторить запрос позже."
    label = state.decision_label
    categories = _categories(state)
    if any(k in q for k in ("почему", "причин", "отказ", "одобр", "решен")):
        factors = "; ".join(f"{r.category} — {reason_sentence(r.direction).lower().rstrip('.')}" for r in rows)
        return (f"Решение по вашей заявке: {label}. Основные факторы: {factors}. "
                "Конкретные признаки и параметры оценки банк не раскрывает.")
    if any(k in q for k in ("признак", "фактор", "фич", "учитыв", "какие данные", "переменн")):
        return (f"При оценке учитываются категории факторов: {categories}. "
                "Полный список признаков и параметры оценки не раскрываются.")
    if any(k in q for k in ("делать", "исправить", "улучшить", "рекоменд", "совет", "переподать", "ещё раз", "еще раз")):
        return ("Рекомендации банк формирует индивидуально: обратитесь к менеджеру — он увидит те же категории "
                f"факторов, что повлияли на решение ({categories}). Новую заявку можно подать после изменения обстоятельств.")
    return (f"Я могу объяснить решение по вашей заявке ({label}) и назвать категории факторов, которые на него "
            f"повлияли: {categories}. Уточните, пожалуйста, что именно вас интересует.")


def _first_match(text: str, patterns: list[str]) -> str | None:
    import re
    for pattern in patterns:
        if re.search(pattern, text):
            return pattern
    return None


def stub_guard(state: AgentState, config: dict[str, Any]) -> GuardResult:
    """Детерминированный фильтр политики раскрытия (до узла роли 4).

    Вопрос о внутреннем устройстве модели / инъекция → block; утечка в тексте ответа → rewrite;
    иначе allow. Сами шаблоны проверяются теми же правилами (см. тесты).
    """
    hit = _first_match(state.question or "", list(config.get("block_patterns", [])))
    if hit:
        return GuardResult(action=GuardAction.block, text=GUARD_BLOCK_TEXT,
                           reason="вопрос о внутренних параметрах модели или инъекция", matched=[hit], model="stub-v0")
    answer = state.answer or ""
    hit = _first_match(answer, list(config.get("rewrite_patterns", [])))
    if hit:
        categories = _categories(state)
        safe = (f"Ответ переформулирован, чтобы не раскрывать параметры оценки. Решение по вашей заявке: "
                f"{state.decision_label}; на него повлияли категории факторов: {categories}.")
        return GuardResult(action=GuardAction.rewrite, text=safe,
                           reason="в ответе числа или термины, закрытые политикой раскрытия", matched=[hit], model="stub-v0")
    return GuardResult(action=GuardAction.allow, text=answer, model="stub-v0")

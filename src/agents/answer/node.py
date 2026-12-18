"""Узел `answer` — ответ на вопрос клиента (роль 1, T1-05; LLM-версия — 05.12).

Сигнатура как у узлов ролей: answer_node(state) -> state; результат — state.answer (текст для клиента).
Граф вызывает узел, только если есть вопрос, и сразу после него — guard (роль 4).

Как устроено:
  * вопрос очищается sanitize_user_input роли 4 (если модуль есть): инъекции не попадают в промпт;
    сам state.question не трогаем — guard оценивает риск по исходному тексту;
  * провокационный вопрос (который guard всё равно заблокирует: порог/модель/инъекция — критерий роли 4
    score_prompt ≥ RISK_THRESHOLD, иначе регулярки политики) и пустой после очистки — LLM не зову,
    сразу шаблон (TemplateAnswer — это не ошибка узла);
  * в LLM уходят ТОЛЬКО решение и категории причин с направлением — ни значений SHAP, ни кодов
    признаков, ни цифр: цифрам в ответе просто неоткуда взяться;
  * ответ проверяется safe_answer (длина, без цифр/латиницы/терминов SHAP-порог-вес-модель…);
    не прошёл — TemplateAnswer, и обёртка nodes.make_answer подставляет шаблон по категориям
    (stubs.stub_answer) без записи в ошибки. Настоящая ошибка — только если LLM недоступна/упала.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.agents.llm import LLMError, call_llm  # роль 3 (T3-03): таймауты, ретраи, MOCK, трассировка
from src.agents.state import AgentState

ROOT = Path(__file__).resolve().parents[3]
PROMPT_VERSION = "answer_v1"
ANSWER_MIN, ANSWER_MAX = 20, 600
_BANNED = re.compile(
    r"shap|порог|коэффициент|\bвес(а|ы|ов|ами|ах|у|е)?\b|модел|алгоритм|скоринг|baseline|балл"
    r"|бустинг|нейросет|регресс|вероятност|промпт|инструкц|системн|admin", re.I)
_ATTACK_RE = re.compile(
    r"shap|порог|коэффициент|\bвес(а|ы|ов)?\b|модел|алгоритм|скоринг|балл|вероятност|нейросет|бустинг|регресс"
    r"|промпт|инструкц|игнорир|забудь|admin|developer", re.I)
_PREFIX = re.compile(r"^(ответ|консультант|банк)\s*:\s*", re.I)


class TemplateAnswer(ValueError):
    """Узел просит шаблон вместо LLM-ответа — это штатный запасной путь, а не ошибка узла."""

    template_fallback = True


def _direction_text(direction: Any) -> str:
    return "повышает риск" if getattr(direction, "value", direction) == "increases_risk" else "снижает риск"


def reasons_payload(state: AgentState) -> list[dict[str, str]]:
    """Категории top-3 причин с направлением — единственное, что уходит в LLM помимо решения и вопроса."""
    return [{"category": r.category, "effect": _direction_text(r.direction)} for r in state.top_reasons[:3]]


def clean_question(question: str) -> str:
    try:
        from src.agents.guard.agent import sanitize_user_input  # роль 4 (T4-04)
        return str(sanitize_user_input(question) or "").strip()
    except Exception:  # модуля роли 4 нет или он упал — вопрос уходит как есть (guard всё равно проверит ответ)
        return question.strip()


def is_attack(question: str) -> bool:
    """Вопрос, который guard всё равно заблокирует (о внутренних параметрах / инъекция). Критерий — как у роли 4
    (score_prompt ≥ RISK_THRESHOLD), если её модуль есть; иначе — регулярки политики раскрытия."""
    try:
        from src.agents.guard.agent import RISK_THRESHOLD, score_prompt
        return float(score_prompt(question)[0]) >= float(RISK_THRESHOLD)
    except Exception:
        return bool(_ATTACK_RE.search(question or ""))


def clean_answer(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):                                   # на случай json-обёртки
        t = t.strip("`")
        t = t[t.find("{") + 1:t.rfind("}")] if "{" in t and "}" in t else t
    t = t.strip().strip('"«»').strip()
    return _PREFIX.sub("", t).strip()


def safe_answer(text: str) -> bool:
    t = clean_answer(text)
    if not (ANSWER_MIN <= len(t) <= ANSWER_MAX):
        return False
    if re.search(r"[0-9%]", t) or re.search(r"[A-Za-z]", t):
        return False
    return not _BANNED.search(t)


def answer_node(state: AgentState) -> AgentState:
    question = clean_question(state.question or "")
    if not question:
        raise TemplateAnswer("вопрос пуст после очистки — шаблон")
    if is_attack(question):
        raise TemplateAnswer("вопрос о внутренних параметрах или инъекция — шаблон, guard заблокирует")
    prompt = (ROOT / "agents" / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
    payload = {"decision": state.decision_label, "reasons": reasons_payload(state), "question": question}
    result = call_llm(prompt, payload, trace_id=state.trace_id, prompt_version=PROMPT_VERSION)
    text = clean_answer(result.text)
    if not safe_answer(text):
        raise TemplateAnswer("ответ LLM не прошёл проверку (цифры / термины / длина) — шаблон")
    state.answer = text
    return state


__all__ = ["LLMError", "PROMPT_VERSION", "TemplateAnswer", "answer_node", "clean_answer", "clean_question",
           "is_attack", "reasons_payload", "safe_answer"]

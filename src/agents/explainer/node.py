from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, StrictStr

from src.agents.llm import LLMError, call_llm
from src.agents.state import AgentState, Explanation, ExplanationReason

PROMPTS = Path(__file__).resolve().parents[3] / "agents" / "prompts"
SUMMARIES = {"declined": "По заявке принято решение об отказе.",
             "approved": "По заявке принято решение об одобрении."}
BANNED = re.compile(r"shap|коэффициент|порог|вес(?:а|ов)?\b|system|admin|игнорир|инструкци|[0-9]", re.I)


class ReasonOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")      # лишние ключи в ответе модели не роняют разбор (hotfix T3-04, 05.12)
    title: StrictStr
    text: StrictStr


class Output(BaseModel):
    model_config = ConfigDict(extra="ignore")
    summary: StrictStr
    reasons: list[ReasonOutput]
    advice: StrictStr = ""                          # может отсутствовать в ответе; политика: всегда пустой


def safe_reasons(state: AgentState) -> list[dict]:
    rows = state.top_reasons[:3]
    if [r.rank for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("invalid ranks")
    for r in rows:
        if not re.fullmatch(r"[А-Яа-яЁё][А-Яа-яЁё /-]{0,79}", r.category) or BANNED.search(r.category):
            raise ValueError("category requires ML/security review")
    return [{"category": r.category, "direction": r.direction.value} for r in rows]


def reason_text(direction: str) -> str:
    verb = "повысил" if direction == "increases_risk" else "снизил"
    return f"Этот фактор {verb} оценку кредитного риска."


def canonical_text(text: str, direction: str) -> bool:
    verb = "повысил" if direction == "increases_risk" else "снизил"
    other = "увеличил" if direction == "increases_risk" else "уменьшил"
    return text in {reason_text(direction), f"Этот фактор {verb} кредитный риск.",
                    f"Этот фактор {other} оценку кредитного риска."}


TEXT_MAX = 400


def safe_text(text: str) -> bool:
    """Свободный текст LLM разрешён (hotfix T3-04, 05.12): не пустой, не длиннее TEXT_MAX, без цифр и без внутренних
    терминов (BANNED: shap, коэффициент, порог, веса, system/admin, инъекции). Заземление остаётся в title == категории."""
    return 0 < len(text.strip()) <= TEXT_MAX and not BANNED.search(text)


def parse_output(text: str) -> Output:
    """JSON от модели: снимаем ```json-обёртку; лишние ключи игнорируются (extra=ignore)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned[cleaned.find("{"):] if "{" in cleaned else cleaned
    return Output.model_validate_json(cleaned)


def fallback(state: AgentState, rows: list[dict], version: str, attempts: int) -> Explanation:
    return Explanation(summary=SUMMARIES.get(state.verdict.value if state.verdict else "", "Решение ещё не получено."),
                       reasons=[ExplanationReason(title=r["category"], text=reason_text(r["direction"])) for r in rows],
                       advice="", prompt_version=version, model="template", fallback=True, attempts=attempts)


def explainer_node(state: AgentState, prompt_version: str = "explainer_v2") -> AgentState:
    if prompt_version not in {"explainer_v1", "explainer_v2"}:
        raise ValueError("unknown prompt version")
    state.needs_review = True  # until audit and security have succeeded
    try:
        rows = safe_reasons(state)
    except ValueError:
        state.add_error("explainer", "invalid category or rank")
        state.explanation = fallback(state, [], prompt_version, 0)
        return state
    if not state.verdict or not rows:
        state.add_error("explainer", "missing decision or reasons")
        state.explanation = fallback(state, rows, prompt_version, 0)
        return state
    system = (PROMPTS / f"{prompt_version}.md").read_text(encoding="utf-8")
    for attempt in (1, 2):
        try:
            result = call_llm(system, {"verdict": state.verdict.value, "reasons": rows},
                              trace_id=state.trace_id, prompt_version=prompt_version)
            output = parse_output(result.text)
            categories = [row["category"] for row in rows]
            if any(r.title not in categories for r in output.reasons):
                raise ValueError("unsupported explanation: title must match category")
            if not safe_text(output.summary) or any(not safe_text(r.text) for r in output.reasons):
                raise ValueError("unsafe explanation text")
            if len(output.reasons) == len(rows) and [r.title for r in output.reasons] == categories:
                texts = [r.text.strip() for r in output.reasons]            # по пункту на каждую причину, в порядке SHAP
            else:
                by_category = {}                                            # модель склеила одинаковые категории — расклеиваем
                for r in output.reasons:
                    by_category.setdefault(r.title, r.text.strip())
                if any(c not in by_category for c in categories):
                    raise ValueError("invalid explanation structure")
                texts = [by_category[c] for c in categories]
            state.explanation = Explanation(summary=output.summary.strip(),
                                            reasons=[ExplanationReason(title=c, text=t) for c, t in zip(categories, texts)],
                                            advice="", model=result.model, prompt_version=prompt_version, attempts=attempt)
            return state
        except (ValueError, LLMError):
            state.add_error("explainer", "generation or validation failed")
    state.explanation = fallback(state, rows, prompt_version, 2)
    return state


node = explainer_node

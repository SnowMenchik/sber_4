from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from src.agents.explainer.node import PROMPTS, SUMMARIES, canonical_text, safe_reasons, safe_text
from src.agents.llm import LLMError, _setting, call_llm
from src.agents.state import AgentState, Audit, AuditClaim, AuditVerdict


class ClaimOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")       # лишние ключи в ответе модели не роняют разбор (hotfix T3-05, 05.12)
    claim: str
    supported: bool                                  # не StrictBool: «true»/«да» тоже принимаются
    evidence: str


class AuditOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    claims: list[ClaimOutput]


def summary_consistent(summary: str, verdict: str) -> bool:
    """Summary свободной формой, но не противоречит вердикту (hotfix T3-05, 05.12): при отказе нет слов «одобр…»,
    при одобрении — «отказ/отклон…»; без цифр и запрещённых терминов (safe_text)."""
    text = summary.strip().lower()
    if not safe_text(summary):
        return False
    if verdict == "declined":
        return "одобр" not in text
    if verdict == "approved":
        return not any(word in text for word in ("отказ", "отклон"))
    return True


def parse_audit(text: str) -> AuditOutput:
    """JSON от модели: снимаем ```json-обёртку; лишние ключи игнорируются (extra=ignore)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned[cleaned.find("{"):] if "{" in cleaned else cleaned
    return AuditOutput.model_validate_json(cleaned)


def auditor_node(state: AgentState) -> AgentState:
    """Аудит честности (hotfix T3-05, 05.12): summary проверяется детерминированно (вердикт + безопасность),
    утверждения о причинах с точной категорией и безопасным текстом — LLM (промпт auditor_v1). Ответ LLM
    сопоставляется по тексту утверждений: модель может склеить одинаковые пункты — это не ошибка."""
    state.needs_review = True
    try:
        rows = safe_reasons(state)
    except ValueError:
        state.audit = Audit()
        return state
    if not state.verdict or not rows:
        state.audit = Audit()
        return state
    exp = state.explanation
    checks: list[dict] = []
    contradiction = False

    def add(claim: str, supported: bool, evidence: str, local: bool = False) -> None:
        checks.append({"claim": claim, "mock_supported": supported, "evidence": evidence, "local": local})

    strict = _setting("MOCK_LLM") == "1"          # MOCK: детерминированная проверка по старым правилам (тесты роли 3, eval)
    summary_ok = (exp.summary == SUMMARIES[state.verdict.value]) if strict else summary_consistent(exp.summary, state.verdict.value)
    add(exp.summary, summary_ok, "verdict", local=True)
    contradiction = not summary_ok
    for i, row in enumerate(rows):
        if i >= len(exp.reasons):
            add("Отсутствует причина: " + row["category"], False, row["category"])
            continue
        reason = exp.reasons[i]
        if strict:
            ok = reason.title == row["category"] and canonical_text(reason.text, row["direction"])
            contradiction |= reason.title != row["category"] or canonical_text(
                reason.text, "decreases_risk" if row["direction"] == "increases_risk" else "increases_risk")
        else:
            ok = reason.title == row["category"] and safe_text(reason.text)
            contradiction |= reason.title != row["category"]
        add(reason.title + ": " + reason.text, ok, row["category"])
    for reason in exp.reasons[len(rows):]:
        add(reason.title + ": " + reason.text, False, "")
        contradiction = True
    if exp.advice:
        add(exp.advice, False, "")
    # Утверждения, прошедшие локальную проверку, проверяет LLM (не прошедшие наружу не уходят — там могут быть
    # секреты или инъекции). Summary проверен локально и в LLM не отправляется.
    valid = [c for c in checks if c["mock_supported"]]
    to_llm = [c for c in valid if not c["local"]]
    by_claim: dict[str, ClaimOutput] = {}
    model = "prefilter"
    if to_llm:
        try:
            result = call_llm((PROMPTS / "auditor_v1.md").read_text(encoding="utf-8"),
                              {"verdict": state.verdict.value, "reasons": rows,
                               "checks": [{"claim": c["claim"], "evidence": c["evidence"]} for c in to_llm]},
                              trace_id=state.trace_id, prompt_version="auditor_v1")
            llm_claims = parse_audit(result.text).claims
            for c in llm_claims:
                by_claim.setdefault(c.claim.strip(), c)
            if not llm_claims or not any(c["claim"] in by_claim for c in to_llm):
                raise ValueError("claim mismatch")
            model = result.model
        except (ValueError, LLMError):
            state.add_error("auditor", "verification unavailable")
            state.audit = Audit()
            return state
    claims = []
    for check in checks:
        verified = False
        if check["mock_supported"]:
            item = by_claim.get(check["claim"])
            verified = bool(check["local"]) or (
                bool(item) and item.supported and str(item.evidence).strip().lower() == check["evidence"].lower())
        claims.append(AuditClaim(claim=check["claim"] if check["mock_supported"] else "Неподтверждённое утверждение",
                                 supported=verified, evidence=check["evidence"] if verified else ""))
    score = sum(c.supported for c in claims) / len(claims)
    verdict = (AuditVerdict.inconsistent if contradiction or score == 0 else
               AuditVerdict.consistent if score == 1 else AuditVerdict.partially)
    state.audit = Audit(claims=claims, score=score, verdict=verdict, model=model)
    state.needs_review = verdict != AuditVerdict.consistent
    return state


node = auditor_node


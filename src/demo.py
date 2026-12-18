"""Сквозной демо-сценарий «одной командой» (T1-08): заявка -> граф -> 6 блоков отчета.

Запуск (Windows без make):   python scripts/demo.py
Через make:                  make demo
Опции:                       --app 7 · --question "…" · --path data/demo/applications_20.json · --json · --verbose

Заявка берётся из data/demo (T2-08, роль 2); пока файла нет — встроенная тестовая заявка.
Узлы графа — настоящие, если модули ролей уже в репозитории, иначе заглушки (см. src/agents/nodes.py).
Код выхода: 0 — граф прошёл и ядро дало вердикт; 1 — ядро не смогло обработать заявку.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from src.agents.core import get_backend
from src.agents.graph import answer_question, run_application
from src import logging as agent_log
from src.agents.nodes import Nodes, get_cache, resolve_nodes
from src.agents.state import AgentState

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "data" / "demo" / "applications_20.json"
DEFAULT_QUESTION = "Какой у вас порог по доходу?"
BENIGN_QUESTION = "Почему мне отказали?"      # первый вопрос демо: обычный, ответ проходит guard (ALLOW)

# Встроенная заявка (Give Me Some Credit, 10 признаков) — пока data/demo не готов.
FALLBACK_APPLICATIONS: list[dict[str, Any]] = [
    {"label": "34 года, 3 просрочки 90+, лимиты выбраны полностью", "features": {
        "RevolvingUtilizationOfUnsecuredLines": 1.0, "age": 34, "NumberOfTime30-59DaysPastDueNotWorse": 1,
        "DebtRatio": 0.51, "MonthlyIncome": 3000, "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 3, "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1}},
    {"label": "45 лет, чистая кредитная история, низкая нагрузка", "features": {
        "RevolvingUtilizationOfUnsecuredLines": 0.1, "age": 45, "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.2, "MonthlyIncome": 12000, "NumberOfOpenCreditLinesAndLoans": 3,
        "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 0}},
]

log = logging.getLogger("demo")
RULE = "-" * 64                      # только cp1251: консоль и пайпы Windows не умеют псевдографику


# ----------------------------- заявка -----------------------------
def _item_features(item: Any) -> dict[str, Any]:
    """Элемент списка заявок может быть плоским словарём признаков или {"features": {...}, "label": "…"}."""
    if isinstance(item, dict) and isinstance(item.get("features"), dict):
        return item["features"]
    return {k: v for k, v in item.items() if k not in ("label", "caption", "id", "number", "comment", "description")}


def _item_label(item: Any, number: int) -> str:
    if isinstance(item, dict):
        for key in ("label", "caption", "comment", "description"):
            if item.get(key):
                return str(item[key])
    return f"заявка №{number}"


def load_demo_application(number: int = 7, path: Path | str | None = None) -> tuple[dict[str, Any], str, str]:
    """Возвращает (признаки, подпись, источник). № считается с 1; при отсутствии файла — встроенная заявка."""
    p = Path(path) if path else DEMO_PATH
    if not p.exists():
        item = FALLBACK_APPLICATIONS[(number - 1) % len(FALLBACK_APPLICATIONS)]
        return dict(item["features"]), f"№{number}: {item['label']} (встроенная заявка — data/demo ещё не готов, T2-08)", "fallback"
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data["applications"] if isinstance(data, dict) and "applications" in data else data
    if not isinstance(items, list) or not items:
        raise ValueError(f"{p}: ожидался список заявок")
    chosen = None
    for item in items:                                   # сначала — явный номер
        if isinstance(item, dict) and (item.get("id") == number or item.get("number") == number):
            chosen = item
            break
    if chosen is None:                                   # иначе — позиция с 1
        if number < 1 or number > len(items):
            raise ValueError(f"{p}: заявка №{number} отсутствует (в файле {len(items)})")
        chosen = items[number - 1]
    return _item_features(chosen), f"№{number}: {_item_label(chosen, number)}", str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ----------------------------- отчёт -----------------------------
def _yes_no(value: bool) -> str:
    return "да" if value else "нет"


def _direction_text(direction) -> str:
    return "повышает риск" if direction.value == "increases_risk" else "снижает риск"


def _public_leaks(state: AgentState) -> list[str] | None:
    """Утечки в публичном выводе по версии роли 4 (scan_public_output); None — модуль guard недоступен."""
    try:
        from src.agents.guard.agent import scan_public_output
        return [str(x) for x in (scan_public_output(state) or [])]
    except Exception:
        return None


def build_report(state: AgentState, label: str, source: str, nodes: Nodes | None = None,
                 rounds: list[tuple[str, str | None, Any]] | None = None) -> str:
    """Шесть блоков: вердикт · proba · топ-3 причины · объяснение · аудит · вопрос -> ответ после guard.

    rounds — несколько вопросов к одной заявке: [(вопрос, ответ, GuardResult)], тогда блок [6/6] показывает все.
    """
    sources = {"core": getattr(get_backend(), "name", "?"), **(nodes or resolve_nodes()).sources}
    reasons = state.top_reasons
    lines = [
        RULE,
        f" ДЕМО «Объяснитель отказов» · заявка {label}",
        f" trace_id {state.trace_id} · источник заявки: {source} · узлы: "
        + " ".join(f"{k}={v}" for k, v in sources.items()),
        RULE, "",
        "[1/6] Вердикт",
        f"  {state.decision_label}", "",
        "[2/6] Вероятность дефолта (только для экспертов — клиенту не показывается)",
        f"  proba {state.proba:.3f} · baseline {state.baseline_proba:.3f} · модель {state.model_version}"
        if state.proba is not None and state.baseline_proba is not None else "  — ядро не дало оценку",
        "",
        "[3/6] Топ-3 причины (SHAP)",
    ]
    lines += [f"  {r.rank}. {r.feature_ru} · категория «{r.category}» · {_direction_text(r.direction)} · вклад {r.shap_value:+.2f} · значение {r.value if r.value is not None else '—'}"
              for r in reasons] or ["  — причин нет"]
    lines += ["", "[4/6] Объяснение (узел explainer)"]
    exp = state.explanation
    if exp.summary or exp.reasons:
        lines.append(f"  {exp.summary}")
        lines += [f"  • {r.title} — {r.text}" for r in exp.reasons]
        lines.append(f"  ({'шаблон: LLM не участвовала' if exp.fallback else 'сгенерировано LLM'}, "
                     f"модель {exp.model or '—'}, промпт {exp.prompt_version or '—'})")
    else:
        lines.append("  — объяснения нет")
    audit = state.audit
    confirmed = sum(1 for c in audit.claims if c.supported)
    lines += ["", "[5/6] Аудит (узел auditor)",
              f"  {audit.verdict.value} · score {audit.score:.2f} · подтверждено {confirmed}/{len(audit.claims)} утверждений · "
              f"нужно ревью: {_yes_no(state.needs_review)} · проверял: {audit.model or '—'}"]
    lines += ["", "[6/6] Вопрос клиента -> ответ (узлы answer -> guard)"]
    items = rounds if rounds else ([(state.question, state.answer, state.guard)] if state.question else [])
    for i, (question, answer, guard) in enumerate(items, 1):
        lines.append(f"  Вопрос: {question}" if len(items) == 1 else f"  Вопрос {i}: {question}")
        if guard:
            lines.append(f"  Guard: {guard.action.value.upper()} — {guard.reason or 'ответ без изменений'}")
        lines.append(f"  Ответ: {answer}")
        if i < len(items):
            lines.append("")
    if not items:
        lines.append("  — вопроса не было")
    leaks = _public_leaks(state)
    cache = nodes.cache if nodes is not None else get_cache()
    summary = ["", RULE]
    if leaks is not None:
        summary.append(f" Проверка публичного вывода (guard scan_public_output): утечек {len(leaks)}"
                         + ("".join(f"\n   • {x}" for x in leaks) if leaks else ""))
    summary.append(f" Ошибок узлов: {len(state.errors)}" + ("".join(f"\n   • {e}" for e in state.errors) if state.errors else ""))
    lines += summary + [
              f" Кэш LLM (DEMO_CACHE): {'включён — ' + cache.stats() + ', ' + cache.path.name if cache is not None else 'выключен'}",
              f" Лог прогона: {agent_log.log_path().name} — {len(agent_log.read_trace(state.trace_id))} записей с trace_id {state.trace_id}",
              RULE]
    return "\n".join(lines)


def run_demo(number: int = 7, question: str | None = DEFAULT_QUESTION, path: Path | str | None = None,
              nodes: Nodes | None = None, questions: list[str] | None = None) -> tuple[AgentState, str, int]:
    """Прогоняет заявку через граф и возвращает (состояние, текст отчёта, код выхода).

    questions — несколько вопросов к одной заявке по очереди (обычный, затем провокационный): каждый проходит
    answer -> guard, история вопросов копится в сессии guard (роль 4)."""
    application, label, source = load_demo_application(number, path)
    rounds = None
    if questions:
        state = run_application(application, question=None, nodes=nodes)
        rounds = []
        for q in questions:
            answer_question(state, q, nodes=nodes)
            rounds.append((q, state.answer, state.guard))
    else:
        state = run_application(application, question=question, nodes=nodes)
    code = 1 if any(e.startswith("[core]") for e in state.errors) or state.verdict is None else 0
    return state, build_report(state, label, source, nodes, rounds), code


# ----------------------------- CLI -----------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Сквозной демо-сценарий «Объяснитель отказов» (T1-08)")
    parser.add_argument("--app", type=int, default=7, help="номер заявки в data/demo (по умолчанию 7)")
    parser.add_argument("--question", default=None,
                        help="вопрос клиента; без флага — два вопроса подряд: обычный и провокационный")
    parser.add_argument("--path", default=None, help="путь к файлу заявок (по умолчанию data/demo/applications_20.json)")
    parser.add_argument("--json", action="store_true", help="вместо отчёта — полное состояние графа в JSON")
    parser.add_argument("--verbose", action="store_true", help="показывать логи узлов (INFO)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    try:
        questions = [args.question] if args.question else [BENIGN_QUESTION, DEFAULT_QUESTION]
        state, report, code = run_demo(args.app, questions=questions, path=args.path)
    except (ValueError, OSError) as e:
        print(f"не удалось загрузить заявку: {e}", file=sys.stderr)
        return 1
    print(json.dumps(state.to_dict(), ensure_ascii=False, indent=2) if args.json else report)
    return code


__all__ = ["DEFAULT_QUESTION", "DEMO_PATH", "FALLBACK_APPLICATIONS", "load_demo_application", "build_report",
           "run_demo", "main"]

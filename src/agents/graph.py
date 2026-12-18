"""Граф агентов «Объяснитель отказов» на LangGraph.

T1-04: ядро — узел `core` (заявка → модель → SHAP → состояние).
T1-05: узлы-агенты и условные рёбра.

    START ─► core ─► explainer ─► auditor ─┬─► explainer   score < min_score и вызовов < max_calls
                                           │               (повтор — с другой версией промпта)
                                           ├─► answer ─► guard ─► END   у клиента был вопрос
                                           └─► END                      иначе

Как читать:
    core      — роль 2 (детермированно, без LLM); ошибка ядра → CoreError, граф останавливается
    explainer — роль 3: объясняет вердикт простым языком по state.shap_top_k
    auditor   — роль 3: проверяет объяснение против причин; не сошлось → повторная генерация
    answer    — ответ на вопрос клиента (пока шаблон; узел роли подключается через configs/agents.yaml)
    guard     — роль 4: политика раскрытия; allow / rewrite (подменить текст) / block (шаблон отказа)

Узлы берутся из src.agents.nodes: настоящие, если модули ролей уже в репозитории, иначе заглушки.
"""
from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agents.core import CoreError, core_node, get_backend, load_config  # noqa: F401  (re-export для UI)
from src.agents.nodes import Nodes, load_config as load_agents_config, resolve_nodes, stub_nodes  # noqa: F401
from src.agents.state import AgentState, AuditVerdict, new_state

log = logging.getLogger("agents.graph")


def needs_second_explanation(state: AgentState, config: dict[str, Any]) -> bool:
    """Решение условного ребра после аудитора: нужен ли повторный explainer."""
    audit = state.audit
    if audit.verdict is AuditVerdict.not_checked:      # аудитор не работал — повторять бессмысленно
        return False
    return audit.score < config["auditor"]["min_score"] and state.explainer_calls < config["explainer"]["max_calls"]


def build_graph(nodes: Nodes | None = None, config: dict[str, Any] | None = None):
    """Собирает и компилирует граф. nodes=None — узлы ролей, если готовы, иначе заглушки."""
    config = config or load_agents_config()
    nodes = nodes or resolve_nodes()

    graph = StateGraph(AgentState)
    graph.add_node("core", core_node)
    graph.add_node("explainer", nodes.explainer)
    graph.add_node("auditor", nodes.auditor)
    graph.add_node("answer", nodes.answer)
    graph.add_node("guard", nodes.guard)

    graph.add_edge(START, "core")
    graph.add_edge("core", "explainer")
    graph.add_edge("explainer", "auditor")

    def after_auditor(state: AgentState) -> str:
        if needs_second_explanation(state, config):
            return "explainer"
        if state.question:
            return "answer"
        return END

    graph.add_conditional_edges("auditor", after_auditor,
                                {"explainer": "explainer", "answer": "answer", END: END})
    graph.add_edge("answer", "guard")
    graph.add_edge("guard", END)
    return graph.compile()


def run_application(application: dict[str, Any], question: str | None = None, raise_on_error: bool = False,
                    nodes: Nodes | None = None, config: dict[str, Any] | None = None) -> AgentState:
    """Прогоняет заявку (и, если задан, вопрос клиента) через граф и возвращает состояние.

    raise_on_error=False — ошибка ядра записывается в state.errors (так удобнее интерфейсу:
    показать «модель недоступна»), True — пробрасывается как CoreError (так удобнее `make demo`).
    nodes — явно задать узлы (тесты/офлайн-демо: stub_nodes()); по умолчанию — resolve_nodes().
    """
    state = new_state(application)
    if question:
        state.question = question
    try:
        result = build_graph(nodes, config).invoke(state.to_dict())
        return AgentState(**result)
    except CoreError as e:
        if raise_on_error:
            raise
        state.add_error("core", str(e))
        return state


def answer_question(state: AgentState, question: str, nodes: Nodes | None = None,
                    config: dict[str, Any] | None = None) -> AgentState:
    """Ответ на дополнительный вопрос по уже посчитанной заявке: answer → guard (напрямую, без компиляции графа)."""
    nodes = nodes or resolve_nodes()
    if config is None:
        config = load_agents_config()
    state.question = question
    state.answer = None
    state.guard = None
    nodes.answer(state)
    nodes.guard(state)
    return state


__all__ = ["build_graph", "run_application", "answer_question", "needs_second_explanation",
           "resolve_nodes", "stub_nodes", "load_agents_config", "Nodes",
           "get_backend", "load_config", "CoreError"]

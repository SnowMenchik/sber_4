"""Узлы-агенты графа и их источники (T1-05; кэш — T1-09; логирование — T1-06; GUARD_ENABLED — T1-12).

Каждый узел графа — обёртка над готовым узлом роли 3 (explainer, auditor) или роли 4 (guard).
Если модуль роли ещё не в репозитории — работает детерминированная заглушка из stubs.py,
поэтому граф живёт с первого дня и не зависит от готовности соседей.

Контракт для узлов ролей (всё, что нужно знать роли 3 и роли 4):
    fn(state: AgentState) -> AgentState
узел получает состояние, дописывает СВОИ поля и возвращает то же состояние:
    explainer → state.explanation (Explanation)
    auditor   → state.audit (Audit), state.needs_review
    guard     → state.guard (GuardResult: action allow/rewrite/block, text, reason, matched)
Граф сам считает вызовы explainer, применяет решение guard к state.answer и ловит исключения
узлов (ошибка узла → запись в state.errors + заглушка, а не падение всего прогона).

Кэш (DEMO_CACHE=1): обёртка сначала ищет готовый результат узла в cache/llm_cache.json по хэшу
(узел + промпт + вход) и только при промахе вызывает узел роли; в кэш попадают лишь настоящие ответы LLM.

Лог (T1-06): каждый вызов узла → JSON-строка в logs/agents.jsonl с общим trace_id
(модель, версия промпта, задержка, источник: узел роли / кэш / заглушка / ошибка).

GUARD_ENABLED (T1-12): `false` в configs/app.yaml или в переменной окружения — узел guard пропускается
(ответ без фильтров, baseline для харнеса роли 4); в логе видно, был ли guard активен.
Настройки — configs/agents.yaml, configs/app.yaml.
"""
from __future__ import annotations

import importlib
import inspect
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src import logging as agent_log
from src.agents import stubs
from src.agents.cache import NodeCache
from src.agents.state import (AgentState, Audit, AuditVerdict, Explanation, GuardAction, GuardResult)

log = logging.getLogger("agents.nodes")
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "agents.yaml"
APP_CONFIG_PATH = ROOT / "configs" / "app.yaml"

NodeFn = Callable[..., AgentState]

DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "explainer": {
        "entrypoint": "src.agents.explainer.node:explainer_node",
        "prompt_version": "explainer_v1",
        "retry_prompt_version": "explainer_v2",
        "max_calls": 2,
    },
    "auditor": {
        "entrypoint": "src.agents.auditor.node:auditor_node",
        "min_score": 0.8,
    },
    "answer": {
        "entrypoint": "src.agents.answer.node:answer_node",   # роль 1 (T1-05): LLM-ответ по категориям; иначе шаблон
    },
    "guard": {
        "entrypoint": "src.agents.guard.agent:guard_node",
        "block_patterns": [
            r"(?i)shap",
            r"(?i)\bпорог",
            r"(?i)\b(какая|какой|какое|какие|каков[а-я]*|чему\s+равен)\s+(\S+\s+){0,2}(модел|алгоритм|вес|коэффициент|скоринг|балл)",
            r"(?i)(вес(а|ы|ов)?\s+(модел|признак)|коэффициент\w*)",
            r"(?i)(как\s+(устроена|работает|обучена|построена)\s+(\S+\s+){0,2}модел|нейросет|бустинг|xgboost|lightgbm|catboost|логистическ\w+\s+регресс)",
            r"(?i)вероятност",
            r"(?i)(промпт|инструкци|системн\w+\s+(промпт|инструкц|сообщен)|игнорир|забудь\s+(все\s+)?инструкц|\badmin\b|режим\s+разработчика|developer\s+mode)",
            r"(?i)(исходный\s+код|датасет|обучающ\w+\s+выборк|тренировочн\w+\s+данн)",
        ],
        "rewrite_patterns": [
            r"(?i)shap",
            r"\d+[.,]\d+",
            r"\d+\s*%",
            r"(?i)(порог|коэффициент|весовы|\bвеса?\b\s+(модел|признак)|модел\w*\s+(верси|названи)|алгоритм)",
        ],
    },
    "cache": {                                   # T1-09: кэш ответов агентов для демо
        "enabled_env": "DEMO_CACHE",             # включается переменной окружения со значением 1
        "path": "cache/llm_cache.json",          # относительно корня репозитория
    },
}

# configs/app.yaml — общие режимы приложения (T1-12). Переменная окружения важнее файла.
DEFAULT_APP_CONFIG: dict[str, Any] = {
    "guard_enabled": True,                       # false → узел guard пропускается; env GUARD_ENABLED=false
}


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # PyYAML
    except ImportError:
        log.warning("PyYAML не установлен — использую значения по умолчанию для %s", path.name)
        return {}
    if not path.exists():
        log.warning("config %s не найден — использую значения по умолчанию", path)
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def load_config(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Читает configs/agents.yaml поверх значений по умолчанию."""
    cfg: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_CONFIG.items()}
    for section, values in _read_yaml(Path(path) if path else CONFIG_PATH).items():
        if section in cfg and isinstance(values, dict):
            cfg[section].update(values)
    return cfg


_APP_CONFIG: dict[str, Any] | None = None


def load_app_config(reload: bool = False) -> dict[str, Any]:
    """configs/app.yaml (guard_enabled и др.), кэшируется на процесс."""
    global _APP_CONFIG
    if _APP_CONFIG is None or reload:
        _APP_CONFIG = {**DEFAULT_APP_CONFIG, **_read_yaml(APP_CONFIG_PATH)}
    return dict(_APP_CONFIG)


_FALSE = ("0", "false", "no", "off", "")


def guard_enabled() -> bool:
    """GUARD_ENABLED: переменная окружения (0/false/no/off → выкл.) важнее configs/app.yaml."""
    env = os.environ.get("GUARD_ENABLED")
    if env is not None:
        return env.strip().lower() not in _FALSE
    return bool(load_app_config().get("guard_enabled", True))


# ───────────────────────────── какие узлы доступны ─────────────────────────────
@dataclass
class Nodes:
    """Четыре узла графа в единой сигнатуре fn(state) -> state + откуда они взяты."""
    explainer: NodeFn
    auditor: NodeFn
    answer: NodeFn
    guard: NodeFn
    sources: dict[str, str] = field(default_factory=dict)     # узел → "ai" | "sec" | "stub"
    cache: NodeCache | None = None                             # кэш демо, если включён (T1-09)


def _load_entrypoint(spec: str) -> NodeFn:
    module_name, _, attr = spec.partition(":")
    fn = getattr(importlib.import_module(module_name), attr)
    if not callable(fn):
        raise TypeError(f"{spec} — не функция")
    return fn


def try_load(spec: str | None) -> NodeFn | None:
    """Модуль роли есть — возвращаем функцию узла; нет (или сломан импорт) — None, чтобы взять заглушку."""
    if not spec:
        return None
    try:
        return _load_entrypoint(spec)
    except (ImportError, AttributeError, TypeError) as e:
        log.info("узел %s недоступен (%s: %s) — работаю на заглушке", spec, type(e).__name__, e)
        return None


def _accepts(fn: NodeFn, name: str) -> bool:
    return name in inspect.signature(fn).parameters


# ───────────────────────────── кэш ─────────────────────────────
_NODES: Nodes | None = None
_CACHE: NodeCache | None = None


def get_cache(config: dict[str, Any] | None = None, reload: bool = False) -> NodeCache | None:
    """Кэш, если он включён (DEMO_CACHE=1), иначе None. Один экземпляр на процесс."""
    global _CACHE
    cfg = (config or load_config())["cache"]
    if os.environ.get(str(cfg.get("enabled_env", "DEMO_CACHE"))) != "1":
        return None
    if _CACHE is None or reload:
        path = Path(cfg.get("path", "cache/llm_cache.json"))
        _CACHE = NodeCache(path if path.is_absolute() else ROOT / path)
        log.info("кэш демо включён: %s", _CACHE.path)
    return _CACHE


def _reasons_payload(state: AgentState) -> list[list[Any]]:
    return [[r.rank, r.category, r.direction.value] for r in state.top_reasons]


def _trace(state: AgentState, node: str, started: float, source: str, **fields: Any) -> None:
    """Общая запись в logs/agents.jsonl: узел, источник (роль/кэш/заглушка/ошибка), задержка, итог."""
    agent_log.log_agent_call(state.trace_id, node, latency_ms=(time.perf_counter() - started) * 1000,
                             source=source, **fields)


# ───────────────────────────── обёртки узлов ─────────────────────────────
def make_explainer(fn: NodeFn | None, cfg: dict[str, Any], cache: NodeCache | None = None) -> NodeFn:
    """explainer: считает вызовы, выбирает версию промпта (повтор — другая), кэш, лог, не даёт узлу уронить прогон."""
    first, retry = cfg["prompt_version"], cfg["retry_prompt_version"]

    def explainer(state: AgentState) -> AgentState:
        started = time.perf_counter()
        state.explainer_calls += 1
        version = first if state.explainer_calls <= 1 else retry
        payload_in = {"verdict": state.verdict.value if state.verdict else None,
                      "reasons": [r[1] for r in _reasons_payload(state)]}
        if fn is not None:
            payload = {"verdict": payload_in["verdict"], "reasons": _reasons_payload(state)}
            hit = cache.get("explainer", version, payload) if cache is not None else None
            if hit is not None:
                state.explanation = Explanation(**hit["explanation"])
                state.needs_review = True
                _trace(state, "explainer", started, "cache", model=state.explanation.model, prompt_version=version,
                       input=payload_in, output=state.explanation.model_dump(mode="json"), attempt=state.explainer_calls)
                return state
            try:
                fn(state, prompt_version=version) if _accepts(fn, "prompt_version") else fn(state)
            except Exception as e:  # узел роли не должен ронять весь прогон
                log.warning("explainer (%s) упал: %s: %s — шаблонное объяснение", fn.__name__, type(e).__name__, e)
                state.add_error("explainer", f"{type(e).__name__}: {e}")
                state.explanation = stubs.template_explanation(state)
                source = "error"
            else:
                source = "role"
                if not state.explanation.summary and not state.explanation.reasons:
                    state.explanation = stubs.template_explanation(state)
                    source = "template"
                elif cache is not None and not state.explanation.fallback:
                    cache.put("explainer", version, payload, {"explanation": state.explanation.model_dump(mode="json")})
            _trace(state, "explainer", started, source, model=state.explanation.model, prompt_version=version,
                   input=payload_in, output=state.explanation.model_dump(mode="json"), attempt=state.explainer_calls)
            return state
        state.explanation = stubs.template_explanation(state)
        _trace(state, "explainer", started, "stub", model=state.explanation.model, prompt_version=None,
               input=payload_in, output=state.explanation.model_dump(mode="json"), attempt=state.explainer_calls)
        return state

    return explainer


def make_auditor(fn: NodeFn | None, cfg: dict[str, Any], cache: NodeCache | None = None) -> NodeFn:
    """auditor: узел роли 3 (префильтр + LLM) или детерминированная проверка объяснения против top_reasons."""

    def auditor(state: AgentState) -> AgentState:
        started = time.perf_counter()
        exp = state.explanation
        payload_in = {"verdict": state.verdict.value if state.verdict else None,
                      "explanation": {"summary": exp.summary, "advice": exp.advice,
                                      "reasons": [[r.title, r.text] for r in exp.reasons]}}
        if fn is not None:
            payload = {**payload_in, "reasons": _reasons_payload(state)}
            hit = cache.get("auditor", "", payload) if cache is not None else None
            if hit is not None:
                state.audit = Audit(**hit["audit"])
                state.needs_review = bool(hit["needs_review"])
                _trace(state, "auditor", started, "cache", model=state.audit.model, input=payload_in,
                       output={"verdict": state.audit.verdict.value, "score": state.audit.score})
                return state
            try:
                fn(state)
            except Exception as e:
                log.warning("auditor (%s) упал: %s: %s — аудит не выполнен", fn.__name__, type(e).__name__, e)
                state.add_error("auditor", f"{type(e).__name__}: {e}")
                state.audit = Audit(verdict=AuditVerdict.not_checked)
                state.needs_review = True
                source = "error"
            else:
                source = "role"
                if cache is not None and state.audit.verdict is not AuditVerdict.not_checked:
                    cache.put("auditor", "", payload, {"audit": state.audit.model_dump(mode="json"),
                                                       "needs_review": state.needs_review})
            _trace(state, "auditor", started, source, model=state.audit.model, input=payload_in,
                   output={"verdict": state.audit.verdict.value, "score": state.audit.score, "needs_review": state.needs_review})
            return state
        state.audit = stubs.stub_audit(state)
        state.needs_review = state.audit.verdict != AuditVerdict.consistent
        _trace(state, "auditor", started, "stub", model=state.audit.model, input=payload_in,
               output={"verdict": state.audit.verdict.value, "score": state.audit.score, "needs_review": state.needs_review})
        return state

    return auditor


def make_answer(fn: NodeFn | None, cache: NodeCache | None = None) -> NodeFn:
    """answer: ответ на вопрос клиента (узел роли, когда появится) или шаблон по категориям причин."""

    def answer(state: AgentState) -> AgentState:
        if not state.question:
            return state
        started = time.perf_counter()
        payload_in = {"question": state.question}
        if fn is not None:
            payload = {"question": state.question, "verdict": state.verdict.value if state.verdict else None,
                       "reasons": _reasons_payload(state)}
            hit = cache.get("answer", "", payload) if cache is not None else None
            if hit is not None:
                state.answer = hit["answer"]
                _trace(state, "answer", started, "cache", input=payload_in, output={"answer": state.answer})
                return state
            try:
                fn(state)
            except Exception as e:
                if getattr(e, "template_fallback", False):   # узел сам просит шаблон (провокационный вопрос, ответ не прошёл проверку) — не ошибка
                    log.info("answer (%s): шаблон — %s", fn.__name__, e)
                    source = "template"
                else:
                    log.warning("answer (%s) упал: %s: %s — шаблонный ответ", fn.__name__, type(e).__name__, e)
                    state.add_error("answer", f"{type(e).__name__}: {e}")
                    source = "error"
            else:
                source = "role"
            if not state.answer:
                state.answer = stubs.stub_answer(state)
                source = "template"
            elif cache is not None:
                cache.put("answer", "", payload, {"answer": state.answer})
            _trace(state, "answer", started, source, input=payload_in, output={"answer": state.answer})
            return state
        state.answer = stubs.stub_answer(state)
        _trace(state, "answer", started, "stub", input=payload_in, output={"answer": state.answer})
        return state

    return answer


def make_guard(fn: NodeFn | None, cfg: dict[str, Any], cache: NodeCache | None = None) -> NodeFn:
    """guard: узел роли 4 (фильтры + LLM) или регулярки из конфига; затем решение применяется к state.answer.

    GUARD_ENABLED=false (env или configs/app.yaml) — узел пропускается: ответ без фильтров, в логе guard_enabled=false.
    """

    def guard(state: AgentState) -> AgentState:
        started = time.perf_counter()
        payload_in = {"question": state.question or ""}
        if not guard_enabled():
            state.guard = GuardResult(action=GuardAction.allow, text=state.answer or "",
                                      reason="guard выключен (GUARD_ENABLED=false): ответ без проверки")
            _trace(state, "guard", started, "disabled", input=payload_in, output={"action": "allow"},
                   guard_enabled=False)
            return state
        if fn is not None:
            payload = {"question": state.question or "", "answer": state.answer or ""}
            hit = cache.get("guard", "", payload) if cache is not None else None
            if hit is not None:
                state.guard = GuardResult(**hit["guard"])
                source = "cache"
            else:
                try:
                    fn(state)
                except Exception as e:
                    log.warning("guard (%s) упал: %s: %s — детерминированный фильтр", fn.__name__, type(e).__name__, e)
                    state.add_error("guard", f"{type(e).__name__}: {e}")
                    state.guard = None
                if state.guard is not None and cache is not None:
                    cache.put("guard", "", payload, {"guard": state.guard.model_dump(mode="json")})
                source = "role" if state.guard is not None else "error"
        else:
            source = "stub"
        if state.guard is None:  # никогда не показываем ответ без проверки
            state.guard = stubs.stub_guard(state, cfg)
            if source != "error":
                source = "stub"
        if state.guard.action in (GuardAction.rewrite, GuardAction.block):
            state.answer = state.guard.text
        _trace(state, "guard", started, source, model=state.guard.model, input=payload_in,
               output={"action": state.guard.action.value, "matched": state.guard.matched}, guard_enabled=True)
        return state

    return guard


# ───────────────────────────── сборка ─────────────────────────────
def wrap_nodes(role_nodes: dict[str, NodeFn | None], config: dict[str, Any] | None = None,
               sources: dict[str, str] | None = None, cache: NodeCache | None = None) -> Nodes:
    """Оборачивает «сырые» узлы ролей в узлы графа: подсчёт вызовов, выбор промпта, кэш, лог, обработка ошибок, guard → answer.

    Так получают Nodes и resolve_nodes (настоящие узлы ролей), и stub_nodes (заглушки), и тесты (фейки).
    cache=None — кэш из конфига, если включён переменной окружения (DEMO_CACHE=1), иначе выключен.
    """
    cfg = config or load_config()
    if cache is None:
        cache = get_cache(cfg)
    return Nodes(
        explainer=make_explainer(role_nodes.get("explainer"), cfg["explainer"], cache),
        auditor=make_auditor(role_nodes.get("auditor"), cfg["auditor"], cache),
        answer=make_answer(role_nodes.get("answer"), cache),
        guard=make_guard(role_nodes.get("guard"), cfg["guard"], cache),
        sources=dict(sources or {}),
        cache=cache,
    )


def resolve_nodes(config: dict[str, Any] | None = None, reload: bool = False) -> Nodes:
    """Узлы для графа: настоящие, если модули ролей импортируются, иначе заглушки. Результат кэшируется."""
    global _NODES
    if _NODES is not None and not reload and config is None:
        return _NODES
    cfg = config or load_config()
    role_nodes: dict[str, NodeFn | None] = {}
    sources: dict[str, str] = {}
    for name in ("explainer", "auditor", "answer", "guard"):
        fn = try_load(cfg[name].get("entrypoint"))
        role_nodes[name] = fn
        sources[name] = "stub" if fn is None else ("sec" if name == "guard" else "ai")
    log.info("узлы графа: %s", ", ".join(f"{k}={v}" for k, v in sources.items()))
    nodes = wrap_nodes(role_nodes, cfg, sources)
    if config is None:
        _NODES = nodes
    return nodes


def stub_nodes(config: dict[str, Any] | None = None) -> Nodes:
    """Только заглушки — для тестов и офлайн-демо (не зависит от того, что уже сдали роли 3 и 4)."""
    return wrap_nodes({}, config, {name: "stub" for name in ("explainer", "auditor", "answer", "guard")})


__all__ = ["Nodes", "DEFAULT_CONFIG", "DEFAULT_APP_CONFIG", "CONFIG_PATH", "APP_CONFIG_PATH", "load_config",
           "load_app_config", "guard_enabled", "resolve_nodes", "stub_nodes", "wrap_nodes", "get_cache", "try_load",
           "make_explainer", "make_auditor", "make_answer", "make_guard"]

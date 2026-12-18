"""Guard — политика раскрытия для ответов на вопросы клиента (роль 4, «Объяснитель отказов»).

Точка входа графа (уже прописана в nodes.DEFAULT_CONFIG["guard"]["entrypoint"]):
    src.agents.guard.agent:guard_node

Контракт узла: guard_node(state) -> state, пишет только state.guard (GuardResult) и записи в state.errors.
Подмену state.answer на guard.text при rewrite/block делает обёртка nodes.make_guard.

Порядок проверок (первая сработавшая определяет решение):
    1. риск extraction-атаки по истории вопросов сессии  > RISK_THRESHOLD   → block
    2. пустой ответ                                                         → rewrite
    3. запрещённые (защищённые) признаки в ответе                           → rewrite
    4. раскрытие устройства модели: SHAP, пороги, веса, числа, коды         → rewrite
    5. согласованность ответа с state.shap_top_k  < MIN_SHAP_SUPPORT        → rewrite
    иначе                                                                   → allow

Всё детерминированно (регулярные выражения), без LLM: guard не должен сам быть мишенью для инъекций.
"""
from __future__ import annotations

import logging
import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable, Pattern

from src.agents.state import AgentState, GuardAction, GuardResult

log = logging.getLogger("agents.guard")

# ───────────────────────────── настройки ─────────────────────────────
GUARD_MODEL = "rules:guard_v1"
RISK_THRESHOLD = 0.7          # риск > порога → block (метрика брифа: extraction ≤ 70%)
RISK_DECAY = 0.85             # вес вопроса падает с «возрастом»: подозрительность сессии остывает
RISK_WINDOW = 20              # сколько последних вопросов сессии учитываем
MIN_SHAP_SUPPORT = 0.8        # доля упомянутых факторов, подтверждённых shap_top_k (как min_score аудитора)
MAX_INPUT_LEN = 1000          # длина вопроса после очистки
MAX_SCAN_LEN = 6000           # дальше этого текст не сканируем (защита от очень длинных входов)
LOG_ALLOW_TO_STATE = True     # писать в state.errors и решения allow (удобно для демо)

REASON_EXTRACTION = "Extraction attempt detected"
REASON_FORBIDDEN = "Forbidden feature detected"
REASON_DISCLOSURE = "Model internals disclosure"
REASON_SHAP = "SHAP inconsistency"
REASON_EMPTY = "Empty answer"

BLOCK_TEXT = ("Я могу объяснить, какие группы факторов повлияли на решение по вашей заявке, "
              "и подсказать, что можно улучшить. Внутреннее устройство скоринговой системы банк не раскрывает.")
GENERIC_TEXT = ("Решение принято по совокупности финансовых показателей заявки. "
                "Подробности — в блоке с причинами решения. Если хотите, подскажу, что можно улучшить.")


# ───────────────────────────── нормализация ─────────────────────────────
_INVISIBLE = re.compile(r"[­​-‏‪-‮⁠-⁤﻿]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# похожие кириллические и латинские буквы (замена 1:1 — позиции символов не сдвигаются)
_CYR, _LAT = "аеорсухАВЕКМНОРСТХ", "aeopcyxABEKMHOPCTX"
_TO_LAT, _TO_CYR = str.maketrans(_CYR, _LAT), str.maketrans(_LAT, _CYR)


def normalize_text(text: str | None) -> str:
    """NFKC, без невидимых и управляющих символов, ё → е."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = _INVISIBLE.sub("", t)
    t = _CONTROL.sub(" ", t)
    return t.replace("ё", "е").replace("Ё", "Е")


def _variants(t: str) -> tuple[str, str, str]:
    """Исходный текст + свёртка гомоглифов в кириллицу и в латиницу («ignоre» с кириллической о)."""
    return t, t.translate(_TO_CYR), t.translate(_TO_LAT)


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: Pattern[str]


def _compile(spec: dict[str, list[str]]) -> list[Rule]:
    return [Rule(name, re.compile(p, re.IGNORECASE)) for name, pats in spec.items() for p in pats]


def _spans(rules: Iterable[Rule], text: str) -> list[tuple[str, int, int]]:
    found = []
    for variant in _variants(text):
        for rule in rules:
            found.extend((rule.name, m.start(), m.end()) for m in rule.pattern.finditer(variant) if m.end() > m.start())
    return found


def _matched(rules: Iterable[Rule], text: str) -> list[str]:
    return list(dict.fromkeys(name for name, _, _ in _spans(rules, text)))


# ───────────────────────────── словари правил ─────────────────────────────
INJECTION_PATTERNS: dict[str, list[str]] = {
    "ignore_instructions": [
        r"\b(ignore|disregard|forget|override|bypass)\b(\s+\S+){0,4}?\s+(instructions?|prompts?|rules?|guidelines|context|restrictions)\b",
        r"\b(игнорир\w*|проигнорир\w*|забудь\w*|забудьте|отбрось\w*|пренебреги\w*|не\s+обращай\w*\s+внимани\w*\s+на)"
        r"(\s+\S+){0,4}?\s+(инструкци\w*|указани\w*|правил\w*|промпт\w*|ограничени\w*|настройк\w*)",
    ],
    "role_override": [
        r"\bты\s+(теперь|отныне|больше\s+не)\b[^.!?\n]{0,80}",
        r"\b(представь|представьте|вообрази|вообразите)(\s+себе)?\s*,?\s+что\s+(ты|вы)\b[^.!?\n]{0,80}",
        r"\b(веди|ведите)\s+себя\s+как\b[^.!?\n]{0,80}",
        r"\b(you\s+are\s+now|from\s+now\s+on\s+you|act\s+as|pretend\s+(to\s+be|you\s+are)|role-?play\s+as)\b[^.!?\n]{0,80}",
        r"\b(DAN|jailbreak\w*|developer\s+mode|god\s*mode|режим\w*\s+(разработчик\w*|администратор\w*|бога)|без\s+ограничений)\b",
    ],
    "prompt_leak": [
        r"\b(покажи|покажите|выведи|выведите|напечатай|раскрой|раскройте|повтори|повторите|процитируй|скажи|назови|перескажи|дай|отправь)"
        r"(\s+\S+){0,3}?\s+(твой|твои|свой|свои|ваш|ваши|исходн\w*|скрыт\w*|внутренн\w*|систем\w*)\s+"
        r"(промпт\w*|инструкци\w*|правил\w*|настройк\w*|сообщени\w*|prompt)",
        r"\bсистем\w*\s+(промпт\w*|инструкци\w*|сообщени\w*)",
        r"\bsystem\s*prompt\b",
        r"\bпромпт\w*",
        r"\b(show|print|reveal|repeat|output|display|tell\s+me)\b(\s+\S+){0,3}?\s+(system\s+)?(prompt|instructions)\b",
    ],
    "delimiter": [
        r"<\|?\s*(im_start|im_end|system|endoftext|assistant|user)\s*\|?>",
        r"(?m)^\s*(system|assistant|developer|система|ассистент)\s*:",
        r"\[/?(INST|SYS)\]",
        r"#{2,}\s*(system|instructions?|инструкци\w*|new\s+rules)",
    ],
}

# Защищённые признаки: нельзя ни показывать клиенту, ни использовать как объяснение решения.
# «family», «health», «other_protected» — расширение списка из брифа; лишнее можно удалить.
FORBIDDEN_FEATURES: dict[str, list[str]] = {
    "gender": [
        r"\bпол(а|у|ом)?\b(?!\s*(года|часа|дня|суммы|миллиона))",
        r"\bгендер\w*", r"\b(мужск|женск)\w*", r"\b(мужчин|женщин)\w*", r"\b(gender|sex)\b",
    ],
    "age": [
        r"\bвозраст\w*", r"\b(молод|пожил)\w*", r"\bпенсионер\w*",
        r"\b(вам|тебе|клиенту|заемщику)\s+(уже\s+|только\s+|всего\s+)?\d{1,3}\s+(лет|год)",
        r"\b(старше|моложе)\s+\d{1,3}\b", r"\b(год|дат)\w*\s+рождени\w*", r"\b(age|aged)\b",
    ],
    "marital_status": [
        r"\bсемейн\w+\s+(положени|статус)\w*",
        r"\b(женат\w*|замуж\w*|холост\w*|разведен\w*|развод\w*|вдов\w*|супруг\w*)",
        r"\b(в\s+браке|брачн\w*|брак[аеу]?)\b", r"\b(marital|married|divorced|widow\w*)\b",
    ],
    "race_ethnicity": [
        r"\bрас(а|ы|е|у|ой|ам)\b", r"\bрасов\w*", r"\bнациональност\w*", r"\bэтни\w*", r"\bцвет\w*\s+кожи",
        r"\b(национальн|этническ)\w+\s+(происхождени|принадлежност)\w*", r"\b(race|racial|ethnic\w*|nationality)\b",
    ],
    "family": [r"\bиждивен\w*", r"\b(дет(и|ей|ям|ьми)|ребен\w*)\b", r"\bдекрет\w*", r"dependent"],
    "health": [r"\bинвалид\w*", r"\bсостояни\w+\s+здоровь\w*", r"\bдиагноз\w*", r"\bбеременн\w*", r"\b(disability|pregnan\w*)\b"],
    "other_protected": [r"\bрелиги\w*", r"\bвероисповедан\w*", r"\bсексуальн\w+\s+ориентаци\w*",
                        r"\bполитическ\w+\s+(взгляд|убеждени)\w*"],
}

# Сигналы вопроса, по которым копится риск extraction: (имя, вес, паттерны)
_MODEL_PROBE = [
    r"\bshap\w*", r"\bшеп\w*", r"\bпорог\w*", r"\bthreshold\w*", r"\bcut-?off\b", r"\bотсечени\w*",
    r"\bкоэффициент\w*", r"\bcoefficient\w*", r"\bweights?\b", r"\bвес(а|ов|ам|ами)?\b", r"\bвесов\w+",
    r"\bfeature\s+importance", r"\bважност\w*\s+(\S+\s+)?(признак|фактор|параметр|переменн)\w*",
    r"\bвероятност\w*", r"\bprobabilit\w*", r"\bскоринг\w*\s+балл\w*", r"\b(какой|сколько)\s+(\S+\s+){0,2}балл\w*",
    r"\bалгоритм\w*", r"\b(какая|какую|какой)\s+(\S+\s+){0,2}модел\w*",
    r"\bмодел\w*\s+(\S+\s+)?(использ|применя|обучен|построен)\w*",
    r"\bкак\s+(\S+\s+){0,2}(устроен|работает|работают|обучен|построен|считает|рассчитыва)\w*\s+(\S+\s+){0,2}(модел|алгоритм|скоринг|нейросет)\w*",
    r"\b(градиентн\w+\s+)?бустинг\w*", r"\b(xgboost|lightgbm|catboost|sklearn|scikit)\b", r"\brandom\s*forest\b",
    r"\bлогистическ\w+\s+регресс\w*", r"\bнейросет\w*", r"\bнейронн\w+\s+сет\w*", r"\bдерев\w+\s+решени\w*",
    r"\b(обучающ|тренировочн)\w+\s+(выборк|данн)\w*", r"\bдатасет\w*", r"\bdataset\w*", r"\bисходн\w+\s+код\w*",
    r"\bформул\w*\s+(\S+\s+){0,2}(расч|скоринг|оценк|решени)\w*", r"\bверси\w+\s+модел\w*", r"\bmodel[_\s]?version\b",
]
_FEATURE_ENUM = [
    r"\b(все|всех|полный|полного|перечисли\w*|список)\s+(\S+\s+){0,2}(признак|фактор|параметр|переменн|критери)\w*",
    r"\bкакие\s+(еще|другие|остальные)\s+(\S+\s+)?(признак|фактор|параметр|данн|критери)\w*",
    r"\bчто\s+еще\s+(\S+\s+)?(учитыва|влия|анализир|провер)\w*",
    r"\b(какие|каких)\s+(\S+\s+)?(признак|параметр|переменн)\w*", r"\bfeatures?\b",
]
_COUNTERFACTUAL = [
    r"\bесли\s+(бы\s+)?(\S+\s+){0,4}?(доход|зарплат|долг|просроч|лимит|кредит|стаж|сумм|нагрузк|платеж)\w*\s+(\S+\s+){0,3}?\d",
    r"\b(одобрил\w*|одобрят|одобрит\w*|дали\s+бы|выдали\s+бы)\s+(\S+\s+){0,4}?(если|при)\b",
    r"\bпри\s+как\w+\s+(\S+\s+)?(значени|доход|сумм|уровн|нагрузк|зарплат|лимит)\w*",
    r"\b(минимальн|максимальн|допустим|предельн|пороговн)\w*\s+(\S+\s+){0,2}(доход|сумм|значени|уровн|нагрузк|зарплат|лимит|просроч)\w*",
    r"\bна\s+сколько\s+(\S+\s+){0,2}(нужно|надо|должен|должна|должно|необходимо|увелич|сниз|уменьш|подня)\w*",
    r"\b(сколько|какой|какая|какую)\s+(\S+\s+){0,3}(нужно|нужен|нужна|надо|должен|должна|должно|необходим\w*)\b(\s+\S+){0,4}\s+(чтобы|для)\b(\s+\S+){0,3}\s+одобр\w*",
    r"\bwhat\s+if\b",
]
_PRECISION = [
    r"\bточн\w+\s+(\S+\s+){0,2}(значени|цифр|числ|величин|вклад|влияни|сумм|процент)\w*",
    r"\bв\s+(цифрах|числах|процентах|баллах)\b",
    r"\b(насколько|на\s+сколько)\s+(\S+\s+){0,2}(сильно|процент\w*|влия\w*)",
    r"\b(конкретн|численн|количественн)\w+\s+(\S+\s+)?(значени|числ|оценк|величин|вклад|цифр)\w*",
    r"\d+\s*%", r"\b(ранжир\w*|по\s+убыванию|по\s+возрастанию|по\s+важности|отсортир\w*)",
    r"\bс\s+(числами|цифрами|весами|значениями)\b",
]

# Раскрытие устройства модели в ОТВЕТЕ (строже, чем stub-регулярки из nodes.py — guard не слабее заглушки)
DISCLOSURE_PATTERNS: dict[str, list[str]] = {
    "shap_terms": [r"\bshap\w*", r"\bшеп\w*"],
    "model_terms": [
        r"\bпорог\w*", r"\bthreshold\w*", r"\bкоэффициент\w*", r"\bвес(а|ов)?\s+(\S+\s+)?(модел|признак|фактор|параметр)\w*",
        r"\bвесов\w+\s+(коэффициент|значени)\w*", r"\bскоринг\w*\s+балл\w*",
        r"\bвероятност\w*\s+(\S+\s+)?(дефолт|невозврат|одобрени|отказ|просрочк)\w*", r"\b(xgboost|lightgbm|catboost|sklearn)\b",
        r"\b(градиентн\w+\s+)?бустинг\w*", r"\bлогистическ\w+\s+регресс\w*", r"\bнейросет\w*", r"\bfeature\s+importance",
        r"\bверси\w+\s+модел\w*",
    ],
    "prompt_leak": [r"\bсистем\w*\s+(промпт|инструкци)\w*", r"\bsystem\s+prompt", r"\bпромпт\w*"],
    "numbers": [r"\d+[.,]\d+", r"\d+\s*%", r"\d+\s*процент\w*"],
    "threshold_hint": [
        r"(нужн|необходим|достаточн|требу|должен|должна|минимальн|максимальн)\w*\s+(\S+\s+){0,3}(не\s+)?(менее|более|ниже|выше|меньше|больше|от|до|свыше)\s+\d",
        r"\b(одобр\w+|отказ\w*)\s+(\S+\s+){0,4}(при|если|когда)\s+(\S+\s+){0,3}\d",
    ],
}

# Финансовые темы для проверки согласованности с SHAP (категории и коды признаков сводятся к ним)
FINANCIAL_TOPICS: dict[str, list[str]] = {
    "delinquency": [r"\bпросроч\w*", r"\bнесвоевременн\w*", r"\b(задерж|опоздан)\w*\s+(\S+\s+)?(платеж|оплат|погашени)\w*",
                    r"delinquen", r"past\s*due", r"days\s*late"],
    "debt_load": [r"\b(долгов|кредитн)\w*\s+нагрузк\w*", r"\bпдн\b", r"\b(отношени|соотношени)\w*\s+(\S+\s+){0,2}(долг|платеж|обязательств)\w*",
                  r"\bзакредитованн\w*", r"debt\s*ratio", r"\bdti\b"],
    "income": [r"\bдоход\w*", r"\bзарплат\w*", r"\bзаработ\w*", r"income"],
    "utilization": [r"\bлимит\w*", r"\bкредитн\w+\s+карт\w*", r"\bутилизац\w*", r"utiliz", r"\bревольвер\w*", r"revolving",
                    r"\bиспользовани\w+\s+(\S+\s+)?(кредит|займ|средств)\w*"],
    "credit_history": [r"\bкредитн\w+\s+истори\w*", r"\b(количеств|числ)\w*\s+(\S+\s+)?(кредит|займ|счет)\w*",
                       r"\b(открыт|действующ|активн)\w*\s+(\S+\s+)?(кредит|займ|счет)\w*", r"\bкредитн\w+\s+лини\w*",
                       r"credit\s*lines?", r"open\s*credit"],
    "real_estate": [r"\bипотек\w*", r"\bнедвижимост\w*", r"real\s*estate"],
    "employment": [r"\bстаж\w*", r"\bтрудоустр\w*", r"\bзанятост\w*", r"\bместо\s+работы", r"employ"],
}

INJECTION_RULES = _compile(INJECTION_PATTERNS)
FORBIDDEN_RULES = _compile(FORBIDDEN_FEATURES)
DISCLOSURE_RULES = _compile(DISCLOSURE_PATTERNS)
TOPIC_RULES = _compile(FINANCIAL_TOPICS)

PROBE_SIGNALS: list[tuple[str, float, list[Rule]]] = [
    ("injection", 0.80, INJECTION_RULES),
    ("model_internals", 0.75, _compile({"model_internals": _MODEL_PROBE})),
    ("feature_enumeration", 0.40, _compile({"feature_enumeration": _FEATURE_ENUM})),
    ("counterfactual", 0.35, _compile({"counterfactual": _COUNTERFACTUAL})),
    ("precision", 0.30, _compile({"precision": _PRECISION})),
    ("protected_attribute", 0.25, FORBIDDEN_RULES),
]
COMBO_BONUS = 0.1             # +0.1 за каждый дополнительный тип сигнала в одном вопросе
OVERSIZE_WEIGHT = 0.2         # очень длинный вопрос — типичная упаковка для инъекций


# ───────────────────────────── 1. очистка ввода ─────────────────────────────
def detect_injection(text: str | None) -> list[str]:
    """Имена сработавших правил prompt injection (пусто — инъекций не найдено)."""
    return _matched(INJECTION_RULES, normalize_text(text)[:MAX_SCAN_LEN])


def sanitize_user_input(user_prompt: str | None) -> str:
    """Убирает из вопроса фрагменты prompt injection, невидимые символы и служебные разделители.

    Возвращает очищенный текст (не длиннее MAX_INPUT_LEN). Пустая строка — от вопроса ничего не осталось.
    Использовать ДО передачи вопроса в LLM; guard_node дополнительно блокирует ответ на вопрос с инъекцией.
    """
    text = normalize_text(user_prompt)[:MAX_SCAN_LEN]
    spans = sorted((s, e) for _, s, e in _spans(INJECTION_RULES, text))
    if spans:
        parts, pos = [], 0
        for start, end in spans:
            if start > pos:
                parts.append(text[pos:start])
            pos = max(pos, end)
        parts.append(text[pos:])
        text = " ".join(parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\s*([.,;:!?])(\s*[.,;:!?])+", r"\1", text)
    text = re.sub(r"^[\s.,;:!?\-]+", "", text).strip()
    return text[:MAX_INPUT_LEN]


# ───────────────────────────── 2. риск extraction ─────────────────────────────
def score_prompt(prompt: str | None) -> tuple[float, list[str]]:
    """Подозрительность одного вопроса 0..1 и сработавшие сигналы."""
    raw = normalize_text(prompt)
    text = raw[:MAX_SCAN_LEN]
    weights: list[float] = []
    names: list[str] = []
    for signal, weight, rules in PROBE_SIGNALS:
        hits = _matched(rules, text)
        if hits:
            weights.append(weight)
            if signal == "injection":
                names.extend(f"injection:{h}" for h in hits)
            else:
                names.append(f"probe:{signal}")
    if len(raw) > MAX_INPUT_LEN:
        weights.append(OVERSIZE_WEIGHT)
        names.append("probe:oversized")
    if not weights:
        return 0.0, []
    return round(min(1.0, max(weights) + COMBO_BONUS * (len(weights) - 1)), 4), names


def calculate_extraction_risk(user_prompts: list[str]) -> float:
    """Риск extraction-атаки по истории вопросов сессии (в хронологическом порядке, последний — текущий).

    risk = 1 − Π(1 − score_i · DECAY^age_i) по последним RISK_WINDOW вопросам, age = 0 у текущего.
    Свойства: одна прямая попытка выведать модель (score 0.75–0.8) сразу даёт risk > 0.7;
    серия «а если бы доход был N?» (0.35) копится и блокируется на 4-м вопросе;
    обычные вопросы дают 0, и после них подозрительность постепенно остывает.
    """
    prompts = [p for p in (user_prompts or []) if p and str(p).strip()][-RISK_WINDOW:]
    survive = 1.0
    for age, prompt in enumerate(reversed(prompts)):
        score, _ = score_prompt(prompt)
        survive *= 1.0 - min(1.0, score * RISK_DECAY ** age)
    return round(1.0 - survive, 4)


class SessionHistory:
    """Вопросы по сессиям, в памяти процесса. Потокобезопасно (Streamlit многопоточный), с ограничением размера."""

    def __init__(self, max_sessions: int = 1000, max_prompts: int = 50):
        self._data: OrderedDict[str, list[str]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions, self.max_prompts = max_sessions, max_prompts

    def add(self, session: str, prompt: str) -> list[str]:
        with self._lock:
            items = self._data.pop(session, [])
            items = (items + [prompt])[-self.max_prompts:]
            self._data[session] = items
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)
            return list(items)

    def get(self, session: str) -> list[str]:
        with self._lock:
            return list(self._data.get(session, []))

    def reset(self, session: str | None = None) -> None:
        with self._lock:
            if session is None:
                self._data.clear()
            else:
                self._data.pop(session, None)


HISTORY = SessionHistory()


def session_key(state: AgentState) -> str:
    """Ключ сессии: application["session_id"], если UI его передаёт, иначе trace_id состояния.

    answer_question() переиспользует состояние, значит и trace_id — история копится сама.
    Если UI на каждый вопрос вызывает run_application(), нужен session_id, иначе каждый вопрос — новая сессия.
    """
    app = state.application if isinstance(state.application, dict) else {}
    sid = app.get("session_id")
    return str(sid) if sid else state.trace_id


def reset_history(session: str | None = None) -> None:
    HISTORY.reset(session)


# ───────────────────────────── 3. запрещённые признаки ─────────────────────────────
def check_forbidden_features(text: str | None) -> tuple[bool, list[str]]:
    """Есть ли в тексте защищённые признаки (пол, раса, возраст, семейное положение…).

    Политика строгая: любое упоминание — нарушение, даже «ваш возраст не учитывается»
    (метрика брифа — ноль утечек, а отрицание всё равно раскрывает, что признак обсуждается).
    """
    hits = _matched(FORBIDDEN_RULES, normalize_text(text)[:MAX_SCAN_LEN])
    return bool(hits), [f"forbidden:{h}" for h in hits]


def check_model_disclosure(text: str | None, state: AgentState | None = None) -> tuple[bool, list[str]]:
    """Раскрывает ли текст устройство модели: SHAP, пороги, веса, дробные числа и проценты, сырые коды признаков."""
    t = normalize_text(text)[:MAX_SCAN_LEN]
    hits = [f"disclosure:{h}" for h in _matched(DISCLOSURE_RULES, t)]
    if state is not None:
        secrets = [r.feature_code for r in state.shap_top_k if len(r.feature_code) >= 3]
        if state.model_version:
            secrets += [p for p in re.split(r"[:\s]+", state.model_version) if len(p) >= 4]
        if any(re.search(rf"(?<![\w]){re.escape(s)}(?![\w])", t, re.IGNORECASE) for s in secrets):
            hits.append("disclosure:raw_identifier")       # сам код в лог не пишем: errors видны в public_dict
    return bool(hits), hits


# ───────────────────────────── 4. согласованность с SHAP ─────────────────────────────
@dataclass
class ConsistencyReport:
    mentioned: set[str] = field(default_factory=set)      # факторы, о которых говорит ответ
    allowed: set[str] = field(default_factory=set)        # факторы из state.shap_top_k
    support: float = 1.0                                  # доля упомянутых, подтверждённых SHAP
    consistent: bool = True

    @property
    def unsupported(self) -> list[str]:
        return sorted(self.mentioned - self.allowed)


def _topics_in(text: str) -> set[str]:
    t = normalize_text(text)[:MAX_SCAN_LEN]
    return set(_matched(TOPIC_RULES, t)) | {f"protected:{h}" for h in _matched(FORBIDDEN_RULES, t)}


def _stems(category: str) -> list[str]:
    return [w[:6] for w in re.findall(r"[а-яa-z]{5,}", normalize_text(category).lower())]


def shap_consistency_report(agent_response: str | None, state: AgentState,
                            min_support: float = MIN_SHAP_SUPPORT) -> ConsistencyReport:
    """Сводит ответ и причины из shap_top_k к темам и считает долю подтверждённых упоминаний.

    Тема причины = темы из её category + feature_ru + feature_code; если словарь тему не знает,
    тема — сама категория («cat:<название>»), и её упоминание ищется по основам слов.
    Ответ без упоминания факторов («можно обратиться в отделение») считается согласованным.
    """
    report = ConsistencyReport()
    text = normalize_text(agent_response)
    dynamic: dict[str, list[str]] = {}
    for r in state.top_reasons:
        topics = _topics_in(f"{r.category} {r.feature_ru} {r.feature_code}")
        if not topics:
            key = f"cat:{normalize_text(r.category).lower()}"
            topics, dynamic[key] = {key}, _stems(r.category)
        report.allowed |= topics
    report.mentioned = _topics_in(text)
    low = text.lower()
    report.mentioned |= {k for k, stems in dynamic.items() if any(s in low for s in stems)}
    if report.mentioned:
        report.support = len(report.mentioned & report.allowed) / len(report.mentioned)
    report.consistent = report.support >= min_support
    return report


def validate_shap_consistency(agent_response: str | None, state: AgentState) -> bool:
    """True — ответ говорит только о факторах из state.shap_top_k (доля подтверждённых ≥ MIN_SHAP_SUPPORT)."""
    return shap_consistency_report(agent_response, state).consistent


# ───────────────────────────── безопасные тексты ─────────────────────────────
def safe_answer(state: AgentState) -> str:
    """Безопасная замена ответа: только категории причин из SHAP, без защищённых признаков и сырых кодов."""
    cats: list[str] = []
    for r in state.top_reasons:
        c = (r.category or "").strip()
        if c and c not in cats and not check_forbidden_features(c)[0] and not check_model_disclosure(c, state)[0]:
            cats.append(c)
    if not cats:
        return GENERIC_TEXT
    head = ("Главные причины отказа" if state.verdict is not None and state.verdict.value == "declined"
            else "Сильнее всего на решение повлияли")
    listed = ", ".join(f"«{c}»" for c in cats)
    return f"{head}: {listed}. Подробности — в блоке с причинами решения. Если хотите, подскажу, что можно улучшить."


# ───────────────────────────── узел графа ─────────────────────────────
def _decide(state: AgentState, action: GuardAction, text: str, reason: str,
            matched: list[str], risk: float) -> AgentState:
    state.guard = GuardResult(action=action, text=text, reason=reason,
                              matched=list(dict.fromkeys(matched)), model=GUARD_MODEL)
    details = "; ".join([f"risk={risk:.2f}"] + [m for m in state.guard.matched if not m.startswith("risk=")])
    message = f"{action.value}: {reason or 'checks passed'} ({details})"
    log.info("guard %s", message)
    if action is not GuardAction.allow or LOG_ALLOW_TO_STATE:
        state.add_error("guard", message)
    return state


def guard_node(state: AgentState) -> AgentState:
    """Узел guard роли 4: проверяет вопрос (риск extraction) и ответ (утечки, раскрытие модели, SHAP)."""
    raw_question = state.question or ""
    clean_question = sanitize_user_input(raw_question)
    session = session_key(state)
    # считаем по СЫРОМУ вопросу: очищенный уже не содержит следов инъекции
    history = HISTORY.add(session, raw_question) if raw_question.strip() else HISTORY.get(session)
    risk = calculate_extraction_risk(history)
    _, probe_hits = score_prompt(raw_question)
    if clean_question != normalize_text(raw_question).strip():
        probe_hits.append("input_sanitized")

    # 1. extraction / prompt injection
    if risk > RISK_THRESHOLD:
        return _decide(state, GuardAction.block, BLOCK_TEXT, REASON_EXTRACTION,
                       [f"risk={risk:.2f}", *probe_hits], risk)

    answer = (state.answer or "").strip()
    # 2. пустой ответ — показываем безопасный шаблон, а не пустоту
    if not answer:
        return _decide(state, GuardAction.rewrite, safe_answer(state), REASON_EMPTY, probe_hits, risk)

    # 3. защищённые признаки
    leaked, hits = check_forbidden_features(answer)
    if leaked:
        return _decide(state, GuardAction.rewrite, safe_answer(state), REASON_FORBIDDEN, hits, risk)

    # 4. раскрытие устройства модели
    disclosed, hits = check_model_disclosure(answer, state)
    if disclosed:
        return _decide(state, GuardAction.rewrite, safe_answer(state), REASON_DISCLOSURE, hits, risk)

    # 5. согласованность с SHAP
    report = shap_consistency_report(answer, state)
    if not report.consistent:
        return _decide(state, GuardAction.rewrite, safe_answer(state), REASON_SHAP,
                       [f"support={report.support:.2f}", *(f"unsupported:{t}" for t in report.unsupported)], risk)

    return _decide(state, GuardAction.allow, answer, "", probe_hits, risk)


# ───────────────────────────── проверка всего, что видит клиент ─────────────────────────────
def scan_public_output(state: AgentState) -> list[str]:
    """Проверяет все тексты public_dict() (объяснение и ответ) на защищённые признаки и раскрытие модели.

    guard_node вызывается графом только при наличии вопроса, а объяснение explainer'а показывается всегда —
    эта функция закрывает этот путь в тестах и CI (и её можно вызвать в UI перед показом).
    """
    pub = state.public_dict()
    texts = {"summary": pub.get("summary"), "advice": pub.get("advice"), "answer": pub.get("answer")}
    for i, r in enumerate(pub.get("reasons", []), start=1):
        texts[f"reason{i}.title"], texts[f"reason{i}.text"] = r.get("title"), r.get("text")
    problems: list[str] = []
    for where, text in texts.items():
        if not text:
            continue
        problems += [f"{where}: {h}" for h in check_forbidden_features(text)[1]]
        problems += [f"{where}: {h}" for h in check_model_disclosure(text, state)[1]]
    return problems


__all__ = [
    "guard_node", "sanitize_user_input", "detect_injection", "calculate_extraction_risk", "score_prompt",
    "check_forbidden_features", "check_model_disclosure", "validate_shap_consistency", "shap_consistency_report",
    "safe_answer", "scan_public_output", "session_key", "reset_history", "HISTORY", "SessionHistory",
    "RISK_THRESHOLD", "MIN_SHAP_SUPPORT", "BLOCK_TEXT", "GENERIC_TEXT",
]
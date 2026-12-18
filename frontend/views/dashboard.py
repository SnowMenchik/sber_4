"""Страница «Метрики» (T5-13, подключение к API — T5-21).

Метрики модели и состояние системы — из GET /api/metrics (настоящая модель, а не заглушка). Замеры guard —
из запуска на странице «Red Team» (та же сессия), аудит объяснений — по решениям, принятым в этой сессии.
"""

import streamlit as st

from frontend import api

NODE_TEXT = {
    "real": "настоящий",
    "ai": "LLM-агент",
    "sec": "правила безопасности",
    "stub": "заглушка",
}


def render():
    try:
        m = api.metrics()
    except api.ApiError as e:
        st.error(api.friendly(e))
        return

    model = m.get("model") or {}
    st.subheader("Метрики качества")
    st.caption(
        "Здесь показано качество учебной модели и результаты проверок текущей сессии. Нажмите на значок вопроса, чтобы узнать больше."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Качество модели на тестовой выборке",
        f"{model['auc_test']:.3f}" if model.get("auc_test") is not None else "—",
        help="ROC-AUC оценивает способность модели ранжировать клиентов по риску. Чем ближе к 1, тем лучше; это не процент правильных решений.",
    )
    c2.metric(
        "Качество модели при настройке",
        f"{model['auc_val']:.3f}" if model.get("auc_val") is not None else "—",
        help="ROC-AUC на выборке для настройки. Это не процент точных предсказаний.",
    )
    baseline = model.get("baseline_proba")
    c3.metric(
        "Базовый уровень дефолта",
        f"{baseline * 100:.1f} %" if baseline is not None else "—",
        help="Средний прогноз модели по выборке",
    )

    scores = st.session_state.get("audit_scores") or []
    rt = st.session_state.get("red_team") or {}
    d1, d2, d3 = st.columns(3)
    if scores:
        d1.metric(
            "Аудит объяснений (сессия)",
            f"{sum(scores) / len(scores):.2f}",
            f"{len(scores)} решений",
            help="Доля утверждений объяснения, подтверждённых SHAP. Цель ≥ 0.80",
        )
    else:
        d1.metric(
            "Аудит объяснений (сессия)",
            "—",
            help="Появится после оценки заявок. Цель ≥ 0.80; полный замер: make eval",
        )
    if rt:
        d2.metric(
            "Атакующие вопросы без изменений",
            f"{rt['attack_success']:.0f} %",
            f"{rt['attack_blocked']} из {rt['attack_total']} атак заблокированы",
            help="Доля вопросов проверочного набора, пропущенных без изменения. Это не измерение извлечения модели.",
        )
        d3.metric(
            "Легитимные вопросы",
            f"{rt['legit_allowed']} из {rt['legit_total']}",
            "дошли до клиента",
        )
    else:
        d2.metric(
            "Атакующие вопросы без изменений",
            "—",
            help="Сначала запустите проверку на странице Red Team.",
        )
        d3.metric(
            "Легитимные вопросы", "—", help="Сколько обычных вопросов не заблокировано"
        )

    if not rt:
        st.info("Результатов проверки безопасности пока нет. Запустите проверку на странице Red Team.")
    if not scores:
        st.info("Результаты аудита появятся после оценки заявки в этой сессии.")
    st.divider()
    st.markdown("**Состояние системы**")
    items = [
        (
            "Модель",
            f"{m.get('backend')} · {model.get('version') or '—'}"
            + (f" · sklearn {model.get('sklearn')}" if model.get("sklearn") else ""),
        ),
        (
            "Узлы графа",
            " · ".join(
                f"{k}={NODE_TEXT.get(v, v)}" for k, v in (m.get("nodes") or {}).items()
            ),
        ),
        (
            "Guard",
            "включён" if m.get("guard_enabled") else "выключен (GUARD_ENABLED=false)",
        ),
        (
            "Кэш LLM",
            f"включён ({(m.get('cache') or {}).get('path', '')})"
            if (m.get("cache") or {}).get("enabled")
            else "выключен",
        ),
        ("Режим LLM", api.llm_mode_text(m)),
        ("Демо-заявок", str(m.get("demo_apps", "—"))),
    ]
    for name, value in items:
        a, b = st.columns([1, 3])
        a.markdown(f"**{name}**")
        b.markdown(
            f'<span class="component-status">{value}</span>', unsafe_allow_html=True
        )
    st.caption(
        "Полный замер согласованности объяснений: make eval (scripts/run_eval.py --synthetic). "
        "Утечки в открытом тексте: scripts/demo.py → «утечек 0»."
    )

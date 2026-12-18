"""Страница «Настройки» (T5-15, подключение к API — T5-21).

Экспертный режим (?expert=1, T1-15) и живое состояние компонентов из GET /api/metrics. Режимы LLM, кэша и
guard задаются при запуске (scripts/run_site.py): MOCK_LLM=1, DEMO_CACHE=1, GUARD_ENABLED=false.
"""

import streamlit as st

from frontend import api


def render():
    st.subheader("Настройки демонстрации")

    st.markdown("**Режим интерфейса**")
    st.checkbox(
        "Экспертный режим — показывать вероятности и SHAP-вклады",
        value=bool(st.session_state.get("expert")),
        key="expert",
        help="Блок «Технические детали» API отдаёт только по явному запросу; клиентские экраны его не видят.",
    )
    st.caption(
        "Порог решения не показывается нигде: это защищаемый параметр модели (guard блокирует вопросы о нём)."
    )

    st.divider()
    st.markdown("**Состояние компонентов**")
    try:
        m = api.metrics()
        api.health()
    except api.ApiError as e:
        st.error(api.friendly(e))
        return
    model = m.get("model") or {}
    items = [
        ("Frontend", "запущен"),
        ("Backend API", f"{api.API_URL} · отвечает"),
        (
            "ML-модель и SHAP",
            f"backend {m.get('backend')}"
            + (f" · {model.get('version')}" if model.get("version") else "")
            + (
                " (заглушка: models/ не загрузилась)"
                if m.get("backend") != "real"
                else ""
            ),
        ),
        (
            "Узлы-агенты",
            " · ".join(f"{k}={v}" for k, v in (m.get("nodes") or {}).items()),
        ),
        (
            "Guard",
            "включён" if m.get("guard_enabled") else "выключен (GUARD_ENABLED=false)",
        ),
        (
            "Кэш LLM",
            "включён (DEMO_CACHE=1)"
            if (m.get("cache") or {}).get("enabled")
            else "выключен",
        ),
        ("Режим LLM", api.llm_mode_text(m)),
    ]
    for name, status in items:
        a, b = st.columns([1, 2])
        a.markdown(f"**{name}**")
        b.markdown(
            f'<span class="component-status">{status}</span>', unsafe_allow_html=True
        )
    st.caption(
        "Переключатели задаются до запуска в том же окне cmd: set MOCK_LLM=1 · set DEMO_CACHE=1 · "
        "set GUARD_ENABLED=false · затем python scripts\\run_site.py. Секреты — только в .env (GIGACHAT_CREDENTIALS)."
    )

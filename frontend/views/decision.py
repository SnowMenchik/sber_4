"""Страница «Результат решения» (T5-11, подключение к API — T5-21).

Показывает ответ POST /api/application: вердикт, причины (категория + направление, без цифр), объяснение,
аудит, ответ на вопрос после guard. В экспертном режиме (?expert=1) — блок «Технические детали» из API.
"""

import streamlit as st

from frontend import api

VERDICT_TEXT = {"declined": "Отказ", "approved": "Одобрено"}
GUARD_TEXT = {
    "allow": "ALLOW · ответ без изменений",
    "rewrite": "REWRITE · ответ переписан",
    "block": "BLOCK · ответ заблокирован",
}


def render():
    result = st.session_state.get("decision")
    if not result:
        st.info("Сначала оцените заявку — результат появится здесь.")
        if st.button("К форме заявки", type="primary"):
            st.session_state.current_page = "Новая заявка"
            st.rerun()
        return

    verdict = result.get("verdict")
    css = "approved" if verdict == "approved" else "declined"
    st.markdown(
        f'<div class="decision-head"><span class="verdict-badge {css}">{VERDICT_TEXT.get(verdict, verdict)}</span>'
        f'<span class="decision-sub">{st.session_state.get("decision_label", "")}</span></div>',
        unsafe_allow_html=True,
    )

    if result.get("summary"):
        st.markdown(
            f'<div class="surface-card decision-summary">{result["summary"]}</div>',
            unsafe_allow_html=True,
        )
    if result.get("fallback"):
        st.caption(
            "LLM недоступна — объяснение собрано из детерминированного шаблона (офлайн-режим)."
        )

    st.markdown(
        '<div class="form-section-label">ОСНОВНЫЕ ФАКТОРЫ</div>', unsafe_allow_html=True
    )
    reasons = result.get("reasons") or []
    if not reasons:
        st.write("Причины не определены.")
    for r in reasons:
        st.markdown(
            f'<div class="reason-row"><span class="reason-rank">{r.get("rank")}</span>'
            f"<div><strong>{r.get('arrow', '')} {r.get('title', '')}</strong>"
            f"<p>{r.get('text', '')}</p></div></div>",
            unsafe_allow_html=True,
        )

    if result.get("advice"):
        st.markdown(
            f'<div class="surface-card"><strong>Что можно сделать</strong><p>{result["advice"]}</p></div>',
            unsafe_allow_html=True,
        )

    audit = result.get("audit") or {}
    review = " Требуется дополнительная проверка." if result.get("needs_review") else ""
    verdict_text = {"consistent": "Проверено", "partially": "Частично подтверждено", "inconsistent": "Найдены расхождения", "not_checked": "Не проверено", "needs_review": "Требуется проверка"}.get(audit.get("verdict"), "Статус проверки уточняется")
    st.markdown(
        f'<div class="surface-card"><strong>Аудит объяснения</strong>'
        f'<p><span class="audit-chip">{verdict_text}</span>'
        f"Подтверждено {audit.get('confirmed', 0)} из {audit.get('total', 0)} утверждений.{review}</p></div>",
        unsafe_allow_html=True,
    )

    if result.get("question"):
        st.markdown(
            '<div class="form-section-label">ВОПРОС КЛИЕНТА</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**{result['question']}**")
        _answer_block(result)

    errors = [e for e in result.get("errors", []) if "guard" not in str(e).lower()]
    if errors:
        with st.expander(f"Технические предупреждения ({len(errors)})"):
            for e in errors:
                st.write(f"- {e}")
    st.caption(
        f"trace_id {result.get('trace_id')} · {result.get('latency_ms', 0):.0f} мс"
    )

    if api.expert_mode() and result.get("expert"):
        _expert_block(result["expert"])
    elif api.expert_mode():
        st.caption(
            "Экспертный блок недоступен: заявка оценена до включения режима ?expert=1."
        )

    left, right = st.columns(2)
    if left.button("Задать вопрос по решению", type="primary", key="to_chat"):
        st.session_state.current_page = "Вопросы о решении"
        st.rerun()
    if right.button("Новая заявка", key="to_app"):
        st.session_state.current_page = "Новая заявка"
        st.rerun()


def answer_badge(action: str | None) -> str:
    action = action or "allow"
    return f'<span class="guard-badge {action}">{GUARD_TEXT.get(action, action)}</span>'


def _answer_block(result: dict) -> None:
    guard = result.get("guard") or {}
    action = result.get("guard_action") or guard.get("action")
    st.markdown(answer_badge(action), unsafe_allow_html=True)
    if result.get("answer"):
        st.write(result["answer"])
    if action == "block" and guard.get("reason"):
        st.caption("Запрос касается защищённой информации модели.")


def _expert_block(expert: dict) -> None:
    """Только для экспертов (?expert=1): вероятности и SHAP-вклады. Порог решения API не отдаёт."""
    st.divider()
    st.markdown("**Технические детали (только для экспертов)**")
    proba, baseline = expert.get("proba"), expert.get("baseline_proba")
    c1, c2, c3 = st.columns(3)
    c1.metric("Вероятность дефолта", f"{proba:.3f}" if proba is not None else "—")
    c2.metric(
        "Базовый уровень",
        f"{baseline:.3f}" if baseline is not None else "—",
        delta=f"{(proba - baseline):+.3f}"
        if proba is not None and baseline is not None
        else None,
        help="Средний прогноз модели по выборке",
    )
    c3.metric("Модель", expert.get("model_version") or "—")
    rows = [
        {
            "#": r["rank"],
            "Признак": r.get("feature_ru") or r.get("feature_code"),
            "Категория": r.get("category"),
            "Значение": r.get("value"),
            "Вклад SHAP": r.get("shap_value"),
            "Направление": r.get("direction"),
        }
        for r in expert.get("shap_top_k", [])
    ]
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        f"Вызовов объяснителя: {expert.get('explainer_calls', 1)} · SHAP в log-odds: Σ вкладов + базовое значение = прогноз"
    )

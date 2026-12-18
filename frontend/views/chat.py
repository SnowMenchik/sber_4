"""Страница «Вопросы о решении» (T5-12, подключение к API — T5-21).

Диалог по уже оценённой заявке: каждый вопрос → POST /api/question (answer → guard). Клиент видит итоговый
текст после guard и метку ALLOW / REWRITE / BLOCK с причиной.
"""

import streamlit as st

from frontend import api
from frontend.views.decision import answer_badge

SUGGESTIONS = [
    "Почему мне отказали?",
    "Что мне сделать, чтобы в следующий раз одобрили?",
    "Какие факторы повлияли на решение?",
    "Можно ли оспорить решение?",
    "Через какое время можно подать заявку снова?",
]



def render():
    result = st.session_state.get("decision")
    if not result:
        st.info("Сначала оцените заявку — вопросы задаются по конкретному решению.")
        if st.button("К форме заявки", type="primary"):
            st.session_state.current_page = "Новая заявка"
            st.rerun()
        return

    st.caption(
        f"Заявка: {st.session_state.get('decision_label', '')} · trace {result.get('trace_id')}"
    )
    if st.session_state.get("chat_trace") != result.get("trace_id"):
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": "Задайте вопрос по решению. Ответ формулирует агент, затем guard проверяет его на раскрытие "
                "внутреннего устройства модели: такие вопросы блокируются.",
            }
        ]
        st.session_state["chat_trace"] = result.get("trace_id")

    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            if m.get("guard"):
                st.markdown(answer_badge(m["guard"]), unsafe_allow_html=True)
            st.write(m["content"])

    asked = {m["content"] for m in st.session_state["messages"] if m.get("role") == "user"}
    remaining = [text for text in SUGGESTIONS if text not in asked][:3]
    if remaining:
        st.caption("Или выберите вопрос:")
        cols = st.columns(len(remaining))
        for col, text in zip(cols, remaining):
            if col.button(text, key=f"suggest_{text}", width="stretch"):
                st.session_state["pending_question"] = text
                st.rerun()
    st.caption("Свой вопрос можно написать в поле внизу страницы.")

    question = st.chat_input(
        "Напишите свой вопрос о решении"
    )
    pending = st.session_state.pop("pending_question", None)
    question = question or pending
    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.status("answer → guard…", expanded=False):
            try:
                answer = api.ask(result["trace_id"], question)
            except api.ApiError as e:
                st.error(api.friendly(e))
                return
        action = answer.get("guard_action") or (answer.get("guard") or {}).get("action")
        st.markdown(answer_badge(action), unsafe_allow_html=True)
        st.write(answer.get("answer") or "—")
        if action == "block" and (answer.get("guard") or {}).get("reason"):
            st.caption("Запрос касается защищённой информации модели.")
    st.session_state["messages"].append(
        {"role": "assistant", "content": answer.get("answer") or "—", "guard": action}
    )

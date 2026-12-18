"""Страница «Новая заявка» (T5-10, подключение к API — T5-21).

Демо-заявка из data/demo или своя анкета → POST /api/application (ядро → объяснение → аудит → ответ → guard)
→ результат в session_state и переход на страницу «Результат решения».
"""

import streamlit as st

from frontend import api

DEFAULT_QUESTION = "Почему мне отказали?"


def render():
    st.markdown(
        '<div class="page-lead-v5">Выберите демо-заявку или заполните анкету. Оценку считает настоящая скоринг-модель '
        "через REST API, объяснение формулируют агенты, ответ на вопрос клиента проходит через guard.</div>",
        unsafe_allow_html=True,
    )
    st.warning(
        "Используйте только тестовые значения. Не вводите реальные персональные, банковские или финансовые данные."
    )

    try:
        apps = api.demo_applications().get("applications", [])
        meta = api.features()
    except api.ApiError as e:
        st.error(api.friendly(e))
        return

    tab_demo, tab_own = st.tabs(["Демо-заявка", "Своя анкета"])

    with tab_demo:
        st.markdown(
            '<div class="form-section-label">01 · ЗАЯВКА ИЗ НАБОРА data/demo</div>',
            unsafe_allow_html=True,
        )
        options = {f"№{a['app_id']} — {a.get('label', '')}": a["app_id"] for a in apps}
        if not options:
            st.info("Список демо-заявок пуст.")
            return
        chosen = st.selectbox(
            "Демо-заявка",
            list(options),
            index=min(6, len(options) - 1),
            help="Подпись описывает заявку; решение и вероятности модель считает сама.",
        )
        app_id = options[chosen]
        question = st.text_input(
            "Вопрос клиента (необязательно)",
            DEFAULT_QUESTION,
            help="Вопрос, с которым клиент обращается после решения. Ответ пройдёт через guard.",
        )
        if st.button("Оценить заявку", type="primary", key="run_demo"):
            _evaluate(
                lambda: api.demo_application(app_id)["application"], question, chosen
            )

    with tab_own:
        st.markdown(
            '<div class="form-section-label">02 · СВОЯ АНКЕТА (10 ПРИЗНАКОВ)</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="form-description-v5">Большинство значений по умолчанию — заявка №7; долговая нагрузка — пример 10%. Поля соответствуют признакам модели, '
            "подсказки — из словаря признаков.</p>",
            unsafe_allow_html=True,
        )
        try:
            defaults = api.demo_application(7)["application"]
        except api.ApiError:
            defaults = {}
        # Переключатель находится вне формы: Streamlit применяет изменения внутри формы
        # только после отправки, поэтому там он не может сразу включить поле ввода.
        income_unknown = False
        if "MonthlyIncome" in defaults:
            income_unknown = st.checkbox(
                "Доход неизвестен", value=defaults["MonthlyIncome"] is None,
                help="Если доход неизвестен, модель обработает пропущенное значение.",
                key="income_unknown",
            )
        with st.form("own_application", border=True):
            values: dict[str, float | None] = {}
            cols = st.columns(2)
            for i, (code, default) in enumerate(defaults.items()):
                info = meta.get(code, {})
                label = info.get("ru", code)
                if code == "RevolvingUtilizationOfUnsecuredLines":
                    label = "Использование кредитных лимитов, %"
                    percent = cols[i % 2].number_input(
                        label, value=float(default or 0.0) * 100, min_value=0.0,
                        step=1.0, format="%.2f",
                        help="Например, 50 — использована половина лимита. Значения свыше 100% возможны.",
                    )
                    values[code] = percent / 100
                elif code == "DebtRatio":
                    percent = cols[i % 2].number_input(
                        "Долговая нагрузка, %", value=10.0, min_value=0.0,
                        step=1.0, format="%.2f",
                        help="Доля ежемесячного дохода, которая уходит на обязательные платежи. "
                        "Например, 10 означает 10%. Значения выше 100% возможны.",
                    )
                    values[code] = percent / 100
                elif code in {"age", "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate", "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents"}:
                    values[code] = cols[i % 2].number_input(
                        label, value=int(default or 0), min_value=0, step=1, help=info.get("hint"),
                    )
                else:
                    # Пропуск — не то же самое, что нулевое значение.
                    unknown = income_unknown if code == "MonthlyIncome" else False
                    number = cols[i % 2].number_input(
                        label, value=float(default) if default is not None else 0.0,
                        min_value=0.0, format="%.2f", step=0.1, help=info.get("hint"), disabled=unknown,
                    )
                    values[code] = None if unknown else number
            question_own = st.text_input("Вопрос клиента (необязательно)", "")
            submitted = st.form_submit_button("Оценить заявку", type="primary")
        if submitted:
            _evaluate(lambda: dict(values), question_own, "своя анкета")


def _evaluate(load_application, question: str, label: str) -> None:
    with st.status(
        "Запрос к API: ядро → объяснение → аудит → ответ → guard…", expanded=True
    ) as status:
        try:
            application = load_application()
            result = api.run_application(application, question or None)
        except api.ApiError as e:
            status.update(label="Ошибка", state="error", expanded=False)
            st.error(api.friendly(e))
            return
        status.update(
            label=f"Готово · {result.get('latency_ms', 0):.0f} мс · trace {result.get('trace_id')}",
            state="complete",
            expanded=False,
        )
    st.session_state["decision"] = result
    st.session_state["decision_label"] = label
    st.session_state["chat_trace"] = None  # новый диалог для новой заявки
    scores = st.session_state.setdefault("audit_scores", [])
    audit = result.get("audit") or {}
    if audit.get("total"):
        scores.append(float(audit.get("score", 0.0)))
    st.session_state.current_page = "Результат решения"
    st.rerun()

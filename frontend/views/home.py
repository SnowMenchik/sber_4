import streamlit as st


def render():
    st.markdown(
        """
        <section class="hero-v5">
          <div class="hero-main">
            <div class="hero-overline">ОБЪЯСНЕНИЕ КРЕДИТНЫХ РЕШЕНИЙ</div>
            <h2>Почему банк принял<br>именно такое решение?</h2>
            <p>Сервис помогает понять, какие факторы повлияли на оценку кредитной заявки. Технические результаты модели превращаются в ясное объяснение — без раскрытия её закрытой внутренней логики.</p>
            <div class="hero-note"><span class="note-line"></span> Понятное объяснение. Контроль раскрытия. Проверяемый результат.</div>
          </div>
          <div class="hero-side">
            <div class="hero-side-title">КАК ЭТО РАБОТАЕТ</div>
            <div class="hero-flow-item"><span>01</span><div><strong>Заявка</strong><small>Входные данные</small></div></div>
            <div class="hero-flow-line"></div>
            <div class="hero-flow-item"><span>02</span><div><strong>Факторы</strong><small>Анализ влияния SHAP</small></div></div>
            <div class="hero-flow-line"></div>
            <div class="hero-flow-item"><span>03</span><div><strong>Объяснение</strong><small>Ответ на понятном языке</small></div></div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-heading-v5">
          <div><div class="section-kicker">ВОЗМОЖНОСТИ</div><h2>Основные сценарии работы</h2></div>
          <p>Три ключевых действия пользователя в одном интерфейсе.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    cards = [
        (
            "01",
            "Оценить заявку",
            "Демо-заявка из набора или своя анкета — решение считает настоящая модель через REST API.",
        ),
        (
            "02",
            "Изучить объяснение",
            "Факторы, повлиявшие на решение, с проверкой аудитора: каждая фраза подтверждена SHAP.",
        ),
        (
            "03",
            "Уточнить детали",
            "Вопрос по решению получает ответ агента — и только после проверки guard попадает клиенту.",
        ),
    ]
    for col, (number, title, description) in zip((c1, c2, c3), cards):
        with col:
            st.markdown(
                f'<article class="scenario-card"><div class="scenario-number">{number}</div><h3>{title}</h3><p>{description}</p></article>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <section class="trust-strip">
          <div class="trust-heading">Принципы работы</div>
          <div class="trust-item"><strong>Понятность</strong><span>Объяснение без сложной терминологии.</span></div>
          <div class="trust-item"><strong>Безопасность</strong><span>Защита внутренней логики скоринга.</span></div>
          <div class="trust-item"><strong>Проверка</strong><span>Контроль качества и устойчивости ответов.</span></div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    try:
        from frontend import api

        m = api.metrics()
        if m.get("backend") != "real":
            st.warning(
                "API отвечает, но модель не загрузилась (backend stub). Проверьте версии scikit-learn — см. README."
            )
    except Exception:  # noqa: BLE001
        st.error(
            "API не запущен. Запустите сайт одной командой: python scripts/run_site.py"
        )

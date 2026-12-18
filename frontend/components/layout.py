import streamlit as st

from frontend import api


@st.cache_data(ttl=5, show_time=False)
def _status() -> tuple[bool, str]:
    try:
        return True, api.status_line()
    except Exception:  # noqa: BLE001 — сайдбар не должен ронять приложение
        return False, f"API недоступен · {api.API_URL}"


def render_sidebar(page_names: list[str], current_page: str) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
              <div class="brand-mark" aria-label="Credit Explain">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path d="M12 2.8 19 5.5v5.7c0 4.5-2.8 7.7-7 10-4.2-2.3-7-5.5-7-10V5.5L12 2.8Z" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>
                  <path d="M8.5 9h7M8.5 12h7M8.5 15h4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
                </svg>
              </div>
              <div class="brand-copy">
                <div class="brand-name">Credit Explain</div>
                <div class="brand-caption">Сервис объяснения кредитных решений</div>
              </div>
            </div>
            <div class="sidebar-section-label">РАЗДЕЛЫ</div>
            """,
            unsafe_allow_html=True,
        )
        for index, page_name in enumerate(page_names):
            if st.button(
                page_name,
                key=f"nav_{index}",
                type="primary" if page_name == current_page else "secondary",
                width="stretch",
            ):
                st.session_state.current_page = page_name
                st.rerun()

        st.toggle("Тёмная тема", key="dark_mode")

        ok, text = _status()
        st.markdown(
            f"""
            <div class="sidebar-foot">
              <span class="sidebar-status-dot{"" if ok else " off"}"></span>
              <span>{text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return st.session_state.get("current_page", current_page)


def render_header(page_title: str) -> None:
    st.markdown(
        f"""
        <div class="product-masthead">
          <div class="masthead-brandline">CREDIT EXPLAIN <span>/</span> ПРОЗРАЧНОСТЬ КРЕДИТНЫХ РЕШЕНИЙ</div>
          <div class="masthead-bottom">
            <h1>{page_title}</h1>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

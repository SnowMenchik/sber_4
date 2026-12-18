import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                      # from src.agents...
sys.path.insert(0, str(ROOT / "frontend"))         # from components... / from views...

import streamlit as st

st.set_page_config(page_title="Credit Explain", page_icon="C",
                   layout="wide", initial_sidebar_state="expanded")

css = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")
if st.session_state.get("dark_mode", False):
    css += "\n" + Path(__file__).with_name("dark.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

from components.layout import render_sidebar, render_header
from views.home import render as render_home
from views.application import render as render_application
from views.decision import render as render_decision
from views.chat import render as render_chat
from views.dashboard import render as render_dashboard
from views.red_team import render as render_red_team
from views.settings import render as render_settings

PAGES = {
    "Главная": render_home,
    "Новая заявка": render_application,
    "Результат решения": render_decision,
    "Вопросы о решении": render_chat,
    "Метрики": render_dashboard,
    "Red Team": render_red_team,
    "Настройки": render_settings,
}

if "current_page" not in st.session_state:
    st.session_state.current_page = "Главная"

selected = render_sidebar(list(PAGES.keys()), st.session_state.current_page)
st.session_state.current_page = selected

render_header(selected)
PAGES[selected]()
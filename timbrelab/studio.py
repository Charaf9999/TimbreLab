"""The studio's console header, section headings and footer."""

from html import escape
from pathlib import Path

import streamlit as st
from timbrelab.i18n import t, toggle_language, translated_html

ROOT = Path(__file__).resolve().parents[1]


def render_studio_header():
    """Draw the slim console strip: wordmark, course tag, status light and language key."""
    css = (ROOT / "assets" / "studio.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")
    with st.container(key="console-strip", horizontal=True, vertical_alignment="center"):
        st.html(translated_html("""
            <div class="console-brand">
                <span class="console-led" aria-hidden="true"></span>
                <span class="console-wordmark">TIMBRELAB</span>
                <span class="console-tag">M112 · MUSIC FEATURE STUDIO</span>
            </div>
        """), width="stretch")
        st.button("Français" if st.session_state.get("language", "en") == "en" else "English",
                  key="language_switch", on_click=toggle_language, icon=":material/translate:")


def section_heading(step, title, description=None):
    """Render an escaped, consistently styled heading for a workspace step."""
    step = step.split(" / ")[0] + " / " + t(step.split(" / ")[-1].title()).upper()
    detail = f'<p class="chapter-description">{escape(t(description))}</p>' if description else ""
    st.html(f'<div class="chapter-heading"><p class="chapter-kicker">{escape(step)}</p>'
            f'<h2>{escape(t(title))}</h2>{detail}</div>')


def show_footer():
    """Close the workspace with a quiet signature line."""
    st.html(translated_html('<footer class="studio-footer"><span>TIMBRELAB</span>'
            '<span>M112 · MUSIC FEATURE STUDIO</span></footer>'))

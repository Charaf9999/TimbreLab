"""The studio's console header, live status display, section headings and footer."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st
from timbrelab.contracts import MODELS
from timbrelab.i18n import t, toggle_language, translated_html

ROOT = Path(__file__).resolve().parents[1]

# Five level bars in a dark key; the middle one is the studio's orange.
LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
  <rect width="32" height="32" rx="6" fill="#1c1c1b"/>
  <rect x="5" y="15" width="3" height="10" rx="1" fill="#f5f4f0"/>
  <rect x="10" y="11" width="3" height="14" rx="1" fill="#f5f4f0"/>
  <rect x="15" y="6" width="3" height="19" rx="1" fill="#ff5a1f"/>
  <rect x="20" y="10" width="3" height="15" rx="1" fill="#f5f4f0"/>
  <rect x="25" y="16" width="3" height="9" rx="1" fill="#f5f4f0"/>
</svg>"""
# st.html sanitises inline SVG away, so the mark travels as an image data URI.
LOGO = ('<img class="console-logo" alt="" src="data:image/svg+xml;base64,'
        + b64encode(LOGO_SVG.encode()).decode() + '">')

# Headline score shown on the display for each task, and how to print it.
HEADLINE = {"classification": ("accuracy", "{:.1%}"), "regression": ("r2", "{:.3f}"),
            "clustering": ("silhouette_score", "{:.3f}")}


def render_studio_header():
    """Draw the console strip and intro panel; return the slot for the live status display."""
    css = (ROOT / "assets" / "studio.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")
    with st.container(key="console-strip", horizontal=True, vertical_alignment="center"):
        st.html(translated_html(f"""
            <div class="console-brand">
                {LOGO}
                <span class="console-wordmark">TIMBRELAB</span>
                <span class="console-tag">M112 · MUSIC FEATURE STUDIO</span>
            </div>
        """), width="stretch")
        st.button("Français" if st.session_state.get("language", "en") == "en" else "English",
                  key="language_switch", on_click=toggle_language, icon=":material/translate:")
    with st.container(key="console-intro", horizontal=True, vertical_alignment="center"):
        st.html(f"""
            <div class="console-intro-text">
                <p>{escape(t("Import a table, explore it, train a model and export the evidence. "
                             "Built around music features, open to any dataset."))}</p>
                <div class="console-chips"><span>{escape(t("Classify"))}</span>
                <span>{escape(t("Regress"))}</span><span>{escape(t("Cluster"))}</span></div>
            </div>
        """, width="stretch")
        return st.empty()


def show_status(slot, filename=None, table=None, result=None):
    """Fill the header display with the current dataset and the last trained model."""
    rows = f"{len(table):,}" if table is not None else "—"
    model, score = "—", "—"
    if result and not result["metadata"].get("sample_preview"):
        metadata = result["metadata"]
        model = next((label for label, name in MODELS[metadata["task"]].items()
                      if name == metadata["model_name"]), metadata["model_name"])
        metric, form = HEADLINE[metadata["task"]]
        value = result["metrics"].get(metric)
        score = form.format(value) if isinstance(value, (int, float)) else "—"
    cells = [("SOURCE", filename or t("No dataset")), ("ROWS", rows), ("MODEL", t(model)), ("SCORE", score)]
    readout = "".join(f'<div><span>{escape(t(label))}</span><b>{escape(str(value))}</b></div>'
                      for label, value in cells)
    meter = "".join("<i></i>" for _ in range(14))
    live = " is-live" if table is not None else ""
    slot.html(f'<div class="console-display{live}"><div class="console-readout">{readout}</div>'
              f'<div class="console-meter" aria-hidden="true">{meter}</div></div>')


def section_heading(step, title, description=None):
    """Render an escaped, consistently styled heading for a workspace step."""
    step = step.split(" / ")[0] + " / " + t(step.split(" / ")[-1].title()).upper()
    detail = f'<p class="chapter-description">{escape(t(description))}</p>' if description else ""
    st.html(f'<div class="chapter-heading"><p class="chapter-kicker">{escape(step)}</p>'
            f'<h2>{escape(t(title))}</h2>{detail}</div>')


def show_footer():
    """Close the workspace with a quiet signature line."""
    st.html(translated_html(f'<footer class="studio-footer"><span>{LOGO}TIMBRELAB</span>'
            '<span>M112 · MUSIC FEATURE STUDIO</span></footer>'))

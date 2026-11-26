from hashlib import sha256
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from timbrelab.i18n import formatter, t, toggle_language, translated_html

import analysis
import models
from timbrelab.charts import exploration_chart, figure_png, plt
from timbrelab.audio_upload import show_wav_upload
from timbrelab.dataset_audit import show_dataset_audit, matching_audit
from timbrelab.contracts import AUDIO_FEATURES, MODELS, validate_result
from timbrelab.data import (
    clear_stale_result, feature_exclusions, identifier_columns,
    numeric_columns, read_csv_bytes, run_fingerprint, validate_selection,
)
from timbrelab.results import csv_bytes, sample_session, show_exports, show_results
from timbrelab.studio import render_studio_header, section_heading, show_footer

ROOT = Path(__file__).resolve().parent
EXAMPLES = {
    "Music genres": ("audio_fixture.csv", "genre"),
}
TASKS = {"Classification": "classification", "Regression": "regression", "Clustering": "clustering"}
IMPORT_CSV = "Import a CSV"
STAGES = ["Import", "Explore", "Configure", "Results", "Export"]


def go_to(stage):
    """Select a workspace tab through Streamlit's per-session state."""
    st.session_state["studio_stage"] = t(stage)


def preview_sample():
    """Open illustrative music predictions without replacing a trained result."""
    st.session_state["preview_sample"] = True
    go_to(STAGES[3])


def show_header():
    """Display the illustrated studio header with automatic ambient motion."""
    render_studio_header()


def select_imported_file():
    """Make an uploaded CSV the active data source."""
    st.session_state["data_source"] = IMPORT_CSV


def import_dataset():
    """Render CSV controls and return the parsed table and source details, or None."""
    section_heading("01 / IMPORT", "Your next discovery starts here.",
                    "Bring your music feature table, or take the studio for a spin with our example.")
    left, right = st.columns([1.5, 1], gap="large")
    with left, st.container(border=True, key="import-upload"):
        st.html(translated_html('<p class="card-kicker">YOUR COLLECTION</p>'))
        st.markdown(t("**CSV from your computer**"))
        st.caption(t("Up to 20 MB. Include column names in the first row."))
        imported = st.file_uploader(t("Choose a CSV file"), type=["csv"], key="csv_upload",
                                    on_change=select_imported_file)
        with st.expander(t("CSV import options")):
            separator = st.selectbox(t("Separator"), ["Auto", "Comma", "Semicolon", "Tab"], format_func=formatter(), key='ui_app.py_64')
            encoding = st.selectbox(t("Encoding"), ["utf-8-sig", "cp1252"],
                                    format_func={"utf-8-sig": "UTF-8", "cp1252": "Windows-1252"}.get, key='ui_app.py_65')
    with right, st.container(border=True, key="import-example"):
        st.html(translated_html('<p class="card-kicker">TAKE IT FOR A SPIN</p>'))
        st.markdown(t("**Data source**"))
        source = st.radio(t("Data source"), [*EXAMPLES, IMPORT_CSV], key="data_source", label_visibility="collapsed", format_func=formatter())
        st.caption(t("Music genres is a synthetic example of music feature data."))
        st.button(t("Preview sample results"), on_click=preview_sample, width="stretch",
                  icon=":material/play_arrow:")
    suggested_target = None
    if source in EXAMPLES:
        filename, suggested_target = EXAMPLES[source]
        content = (ROOT / "data" / "examples" / filename).read_bytes()
        separator, encoding = "Auto", "utf-8-sig"
    else:
        filename = imported.name if imported else ""
        content = imported.getvalue() if imported else None
    if content is None:
        st.info(t("Choose a CSV to import, or select a built-in example."))
        return None
    try:
        table = read_csv_bytes(content, separator, encoding)
    except ValueError as exc:
        st.error(t(f"Could not import {filename}. {exc}"))
        return None
    st.caption(t("{source} · {filename} · {rows} rows · {columns} columns").format(
        source=t("Example dataset" if source in EXAMPLES else "Imported"), filename=filename,
        rows=f"{len(table):,}", columns=f"{len(table.columns):,}"))
    st.button(t("Explore dataset"), type="primary", on_click=go_to, args=(STAGES[1],),
              icon=":material/arrow_forward:")
    return table, content, filename, source, suggested_target, separator, encoding


def main():
    """Build the five-step music workspace and hand validated inputs to a backend."""
    st.set_page_config(page_title="TimbreLab Studio", page_icon="🎛️", layout="wide")
    st.button("Français" if st.session_state.get("language", "en") == "en" else "English",
              key="language_switch", on_click=toggle_language, icon=":material/translate:")
    show_header()
    next_stage = st.session_state.pop("next_stage", None)
    if next_stage:
        go_to(next_stage)
    import_tab, explore, configure, results, exports = st.tabs([t(stage) for stage in STAGES], key="studio_stage", on_change="rerun")
    with import_tab:
        dataset = import_dataset()
        with st.expander(t("Prepare features from WAV recordings")):
            st.markdown(t("Single WAV: open **Results → Listen, measure, predict**. "
                        "For labelled preparation, see [Charaf's extraction instructions]"
                        "(https://github.com/Charaf9999/TimbreLab/blob/fb5350dc15c15eb48c38c8bf197a60e328802c77/docs/audio-dataset.md)."))
            st.caption(t("Prepare labelled folders with python -m audio.batch. "
                       "See the linked instructions for dataset preparation and duplicate grouping."))
    if dataset is None:
        st.session_state.pop("result", None)
        with explore:
            st.info(t("Import a dataset first to see its rows and charts."))
        with configure:
            st.info(t("Import a dataset first to choose an analysis."))
        show_session(results, exports, None)
        return
    table, content, filename, source, suggested_target, separator, encoding = dataset
    missing = int(table.isna().sum().sum())
    # Dataset-specific keys prevent selections from a previous CSV leaking into a new one.
    dataset_key = run_fingerprint(content, {"separator": separator, "encoding": encoding})[:16]

    with explore:
        section_heading("02 / EXPLORE", "Look a little closer.",
                        "Every feature has a story. Explore the shape of your music.")
        st.caption(t(filename))
        for col, label, value in zip(st.columns(4), ["Rows", "Columns", "Missing cells", "Duplicate rows"],
                                     [len(table), len(table.columns), missing, int(table.duplicated().sum())]):
            col.metric(t(label), f"{value:,}")
        if "genre" in table:
            st.metric(t("Genres"), table["genre"].nunique())
            with st.expander(t("Clips per genre")):
                st.dataframe(table["genre"].value_counts().rename_axis("Genre").reset_index(name="Clips"),
                             hide_index=True, width="stretch")
        show_dataset_audit(content)
        st.dataframe(table.head(200), hide_index=True, width="stretch")
        st.caption(t("Showing the first {shown} of {total} rows. Downloads include the full table.").format(
            shown=f"{min(200, len(table)):,}", total=f"{len(table):,}"))
        st.download_button(t("Download current table · CSV"), csv_bytes(table),
                           "timbrelab_data.csv", "text/csv")
        left, right = st.columns([1, 1.6])
        with left:
            st.markdown(t("**Column health**"))
            profile = pd.DataFrame({"Column": table.columns,
                                    "Type": [str(table[c].dtype) for c in table],
                                    "Missing": table.isna().sum().values,
                                    "Distinct": table.nunique().values})
            st.dataframe(profile, hide_index=True, width="stretch")
            if missing:
                st.caption(t("Missing values are included in the counts above."))
        with right:
            chart_target = suggested_target or ("genre" if "genre" in table else None)
            chart_default = list(table.columns).index(chart_target) if chart_target in table.columns else 0
            column = st.selectbox(t("Explore a column"), list(table.columns), index=chart_default, key=f"chart_{dataset_key}", format_func=formatter())
            fig = exploration_chart(table, column)
            try:
                chart = figure_png(fig)
            finally:
                plt.close(fig)
            st.image(chart, width="stretch")
            st.download_button(t("Download this chart · PNG"), chart, "timbrelab_distribution.png", "image/png", on_click="ignore")
            if not pd.api.types.is_numeric_dtype(table[column]) and table[column].nunique() > 15:
                st.caption(t("Showing the 15 most frequent values."))
        with st.expander(t("Numeric summary")):
            numeric = table.select_dtypes(include="number")
            if numeric.empty:
                st.info(t("This table has no numeric columns. Import numeric predictors to configure an analysis."))
            else:
                st.dataframe(numeric.replace([np.inf, -np.inf], np.nan).describe().T, width="stretch")
        st.button(t("Configure analysis"), on_click=go_to, args=(STAGES[2],), icon=":material/tune:")

    with configure:
        section_heading("03 / CONFIGURE", "Shape your experiment.")
        st.caption(t("Choose a music analysis task, then select the audio features to use."))
        task_label = st.radio(t("Task"), list(TASKS), horizontal=True, key=f"task_{dataset_key}", format_func=formatter())
        task = TASKS[task_label]
        st.caption(t({"classification": "Predict a music genre from numeric audio features.",
                    "regression": "Predict a numeric audio measurement, such as tempo in beats per minute (BPM).",
                    "clustering": "Find groups of clips with similar audio features, without using genre labels."}[task]))
        detected_ids = identifier_columns(table)
        identifiers = st.multiselect(t("Identifier columns to exclude"), list(table.columns), default=detected_ids,
                                     key=f"ids_{dataset_key}",
                                     help=t("Keep IDs out of the model. Add any identifier whose name does not end in _id."))
        # Recognised IDs are always excluded, even if removed from the extra-ID selector.
        identifiers = sorted(set(identifiers) | set(detected_ids))
        if detected_ids:
            st.caption(t("Recognised IDs are always excluded: ") + ", ".join(detected_ids))
        possible_targets = [c for c in table if c not in identifiers]
        if task == "regression":
            possible_targets = [c for c in numeric_columns(table) if c not in identifiers and c != "genre"]
        preferred_target = "tempo_bpm" if task == "regression" else suggested_target or "genre"
        if task == "clustering":
            targets = ["(No label)"] + possible_targets
            default = targets.index(preferred_target) if preferred_target in targets else 0
            label = st.selectbox(t("Known label to exclude (optional)"), targets, index=default,
                                 key=f"label_{dataset_key}",
                                 help=t("This column will not be used to form clusters."), format_func=formatter())
            target = None if label == "(No label)" else label
        elif possible_targets:
            default = possible_targets.index(preferred_target) if preferred_target in possible_targets else 0
            target = st.selectbox(t("Target column"), possible_targets, index=default, key=f"target_{dataset_key}_{task}", format_func=formatter())
        else:
            target = None
            st.warning(t("There are no numeric target columns after excluding IDs." if task == "regression"
                       else "There are no target columns after excluding IDs."))
        if task == "regression":
            st.caption(t("The selected target is excluded from predictors. Genre labels and IDs are also excluded."))
        exclusions = feature_exclusions(table, target, identifiers)
        if task == "regression" and "genre" in table:
            exclusions["genre"] = "Genre label: excluded from audio regression"
        available = [c for c in table if c not in exclusions]
        if set(AUDIO_FEATURES).issubset(table.columns):
            available = [c for c in AUDIO_FEATURES if c in available] + [c for c in available if c not in AUDIO_FEATURES]
        model_label = st.selectbox(t("Model"), list(MODELS[task]), key=f"model_{dataset_key}_{task}", format_func=formatter())
        model_name = MODELS[task][model_label]
        # Target changes also reset feature defaults so an old target is never carried over.
        feature_key = f"features_{dataset_key}_{task}_{target}_{model_name}_{','.join(available)}"
        defaults = available[:1] if model_name in {"simple_linear", "polynomial"} else available
        if task == "classification" and target == "genre" and set(AUDIO_FEATURES).issubset(available):
            defaults = list(AUDIO_FEATURES)
        features = st.multiselect(t("Numeric predictors"), available, default=defaults, key=feature_key)
        k, group_column = 3, None
        if task == "clustering":
            k = int(st.number_input(t("Number of clusters"), min_value=2, value=3, step=1, key=f"k_{dataset_key}"))
        else:
            groups = ["(None)"] + [c for c in table if c != target and c not in features]
            default = groups.index("recording_id") if "recording_id" in groups else 0
            group = st.selectbox(t("Keep rows from the same recording/group together"), groups, index=default,
                                key=f"group_{dataset_key}_{task}_{target}_{','.join(features)}", format_func=formatter())
            group_column = None if group == "(None)" else group
            if "recording_id" in table and group_column != "recording_id":
                st.warning(t("Music excerpts should be split by their original recording. Select recording_id for audio evaluation."))
        errors, notices = validate_selection(table, task, target, features, model_name, identifiers, group_column, k)
        audio_schema = task == "classification" and target == "genre" and features == list(AUDIO_FEATURES)
        if audio_schema and "recording_id" in table and group_column != "recording_id":
            errors.append("Select recording_id to keep excerpts of each recording together.")
        if matching_audit(content) and task != "clustering" and group_column != "recording_id":
            errors.append("This GTZAN dataset requires recording_id grouping, including regression.")
        settings = {"task": task, "target": target, "features": features, "model_name": model_name,
                    "identifiers": identifiers, "group_column": group_column, "k": k if task == "clustering" else None,
                    "separator": separator, "encoding": encoding}
        clear_stale_result(st.session_state, run_fingerprint(content, {**settings, "source": source, "filename": filename}))
        for message in notices:
            st.info(t(message))
        for message in errors:
            st.error(t(message))
        with st.expander(t("Excluded columns and reasons")):
            st.dataframe(pd.DataFrame([{"Column": c, "Reason": r} for c, r in exclusions.items()],
                                      columns=["Column", "Reason"]), hide_index=True, width="stretch")
        configuration = {**settings, "dataset_sha256": sha256(content).hexdigest(),
                         "source": source, "dataset_name": filename, "synthetic_example": source in EXAMPLES,
                         "row_count": len(table)}
        is_gtzan = matching_audit(content) is not None
        if is_gtzan:
            configuration["dataset_feature_version"] = "audio_v1"
        if st.button(t("Run analysis"), type="primary", disabled=bool(errors), icon=":material/graphic_eq:"):
            st.session_state.pop("result", None)
            try:
                with st.spinner(t("Running analysis…")):
                    if task == "clustering":
                        result = analysis.run_clustering(table.copy(), features, k)
                    else:
                        split_options = {"use_gtzan_split": True} if is_gtzan and task == "classification" and target == "genre" else {}
                        result = models.train_supervised(
                            table.copy(), task, target, features, model_name, group_column, **split_options
                        )
                    validate_result(result, task, features, model_name)
                    result["metadata"] = {**result["metadata"], "input": configuration}
                    st.session_state["result"] = result
                st.session_state["preview_sample"] = False
                st.session_state["next_stage"] = STAGES[3]
                st.rerun()
            except NotImplementedError as exc:
                st.info(t(str(exc)))
            except ValueError as exc:
                st.error(t(str(exc)))
            except Exception:
                st.error(t("The analysis could not complete. Check the dataset and model settings, then try again."))
                logging.getLogger(__name__).exception("Analysis module failed")
    show_session(results, exports, configuration)


def show_session(results, exports, configuration):
    """Display the sample preview or trained result and its matching downloads."""
    preview = st.session_state.get("preview_sample", False)
    result = sample_session() if preview else st.session_state.get("result")
    with results:
        chart = show_results(result)
        if preview:
            st.button(t("Close sample preview"), on_click=lambda: st.session_state.update(preview_sample=False))
        show_wav_upload(result)
    with exports:
        show_exports(result, chart, configuration)
    show_footer()


if __name__ == "__main__":
    main()

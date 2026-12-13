from hashlib import sha256
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from timbrelab.i18n import formatter, t, translated_html

import analysis
import models
from models.catalog import HYPERPARAMETERS, explain
from models.preparation import IMPUTATION, SCALING
from timbrelab import insights, sources
from timbrelab.charts import exploration_chart, figure_png, plt
from timbrelab.audio_upload import show_wav_upload
from timbrelab.dataset_audit import show_dataset_audit, matching_audit
from timbrelab.contracts import AUDIO_FEATURES, MODELS, validate_result
from timbrelab.data import (
    categorical_columns, clean_table, clear_stale_result, feature_exclusions, identifier_columns,
    numeric_columns, read_csv_bytes, run_fingerprint, validate_selection,
)
from timbrelab.guide import show_guide
from timbrelab.results import csv_bytes, sample_session, show_comparison, show_exports, show_results
from timbrelab.studio import render_studio_header, section_heading, show_footer, show_status

ROOT = Path(__file__).resolve().parent
SYNTHETIC = "Music genres"
TASKS = {"Classification": "classification", "Regression": "regression", "Clustering": "clustering"}
BUILT_IN_SOURCE = "Built-in example"
IMPORT_CSV = "Import a CSV"
LINK_SOURCE = "Link or platform"
CREATE_SOURCE = "Create a table"
SOURCES = [BUILT_IN_SOURCE, IMPORT_CSV, LINK_SOURCE, CREATE_SOURCE]
STAGES = ["Import", "Explore", "Configure", "Results", "Export", "Guide"]
MISSING_OPTIONS = {"keep": "Keep them: the model imputes them from training rows",
                   "drop_rows": "Remove rows that contain a missing value"}
IMPUTATION_LABELS = {"median": "Median", "mean": "Mean", "most_frequent": "Most frequent value"}
SCALING_LABELS = {"auto": "Automatic (standardise, except for trees)", "standard": "Standardise (z-score)",
                  "minmax": "Min–max to [0, 1]", "robust": "Robust (median and IQR)", "none": "No scaling"}
CV_LABELS = {0: "Off (single train/test split)", 3: "3 folds", 5: "5 folds", 10: "10 folds"}


def labels(mapping):
    """Format option keys with their translated labels, capturing the current language."""
    translate = formatter()
    return lambda key: translate(mapping[key])


def go_to(stage):
    """Select a workspace tab through Streamlit's per-session state."""
    st.session_state["studio_stage"] = t(stage)


def preview_sample():
    """Open illustrative music predictions without replacing a trained result."""
    st.session_state["preview_sample"] = True
    go_to(STAGES[3])


def show_header():
    """Display the console header and return the slot for the live status display."""
    return render_studio_header()


def select_imported_file():
    """Make an uploaded CSV the active data source."""
    st.session_state["data_source"] = IMPORT_CSV


@st.cache_data(show_spinner=False, max_entries=16)
def built_in_dataset(label):
    return sources.built_in_csv(label)


def fetch_from_platform(kind, address):
    """Download a dataset from a link or OpenML and keep it for this session."""
    try:
        with st.spinner(t("Downloading…")):
            if kind == "OpenML":
                content, name, target = sources.fetch_openml_csv(address)
            else:
                (content, name), target = sources.fetch_url_csv(address), None
        st.session_state["fetched"] = {"content": content, "name": name, "target": target}
    except ValueError as exc:
        st.session_state["fetch_error"] = str(exc)


def import_dataset():
    """Render the data-source controls and return the parsed dataset details, or None."""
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
        source = st.radio(t("Data source"), SOURCES, key="data_source", label_visibility="collapsed",
                          format_func=formatter())
        st.button(t("Preview sample results"), on_click=preview_sample, width="stretch",
                  icon=":material/play_arrow:")
    suggested_target = suggested_task = None
    content, filename = None, ""
    if source == BUILT_IN_SOURCE:
        with st.container(border=True):
            choice = st.selectbox(t("Built-in dataset"), list(sources.BUILT_IN), key="example_choice",
                                  format_func=formatter())
            _, _, suggested_target, suggested_task, description = sources.BUILT_IN[choice]
            st.caption(t(description))
            if choice == SYNTHETIC:
                st.caption(t("Music genres is a synthetic example of music feature data."))
        content, filename = built_in_dataset(choice)
        separator, encoding = "Auto", "utf-8-sig"
    elif source == IMPORT_CSV:
        filename = imported.name if imported else ""
        content = imported.getvalue() if imported else None
    elif source == LINK_SOURCE:
        with st.container(border=True):
            st.markdown(t("**Extract a dataset from a platform**"))
            kind = st.radio(t("Platform"), ["Direct CSV link", "OpenML"], horizontal=True, key="link_kind",
                            format_func=formatter())
            example = ("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
                       if kind != "OpenML" else "titanic")
            address = st.text_input(t("CSV link" if kind != "OpenML" else "OpenML dataset name or ID"),
                                    placeholder=example, key=f"link_address_{kind}")
            st.caption(t("Public links only (GitHub raw, data.gouv.fr, UCI, Kaggle direct downloads…). "
                         "GitHub page links are converted to raw links automatically."
                         if kind != "OpenML" else
                         "OpenML hosts thousands of open datasets: www.openml.org/search?type=data"))
            st.button(t("Download dataset"), icon=":material/cloud_download:", disabled=not address,
                      on_click=fetch_from_platform, args=(kind, address))
            error = st.session_state.pop("fetch_error", None)
            if error:
                st.error(t(error))
        fetched = st.session_state.get("fetched")
        if fetched:
            content, filename, suggested_target = fetched["content"], fetched["name"], fetched["target"]
            separator, encoding = "Auto", "utf-8-sig"
    else:
        with st.container(border=True):
            st.markdown(t("**Type or paste your own table**"))
            st.caption(t("Edit cells, add rows with +, or paste from a spreadsheet. Rename columns by "
                         "importing a CSV instead. Text columns can be targets or encoded predictors."))
            edited = st.data_editor(sources.STARTER_TABLE, num_rows="dynamic", key="created_table",
                                    width="stretch", hide_index=True)
        content, filename = sources.table_csv(edited), "created_table.csv"
        separator, encoding, suggested_target, suggested_task = "Auto", "utf-8-sig", "genre", "clustering"
    if content is None:
        st.info(t("Choose a CSV to import, or select a built-in example."))
        return None
    try:
        table = read_csv_bytes(content, separator, encoding)
    except ValueError as exc:
        st.error(t(f"Could not import {filename}. {exc}"))
        return None
    st.caption(t("{source} · {filename} · {rows} rows · {columns} columns").format(
        source=t("Example dataset" if source == BUILT_IN_SOURCE else "Imported"), filename=filename,
        rows=f"{len(table):,}", columns=f"{len(table.columns):,}"))
    st.button(t("Explore dataset"), type="primary", on_click=go_to, args=(STAGES[1],),
              icon=":material/arrow_forward:")
    return {"table": table, "content": content, "filename": filename, "source": source,
            "suggested_target": suggested_target, "suggested_task": suggested_task,
            "separator": separator, "encoding": encoding,
            "synthetic": source == BUILT_IN_SOURCE and filename == "audio_fixture.csv"}


def show_cleaning(table, dataset_key):
    """Table-level cleaning; returns the cleaned table and the chosen options."""
    with st.container(border=True):
        st.markdown(t("**Clean the data**"))
        st.caption(t("These steps change the table used by every analysis. Imputation and scaling are "
                     "chosen in Configure and learnt from training rows only."))
        first, second, third = st.columns(3)
        dedupe = first.checkbox(t("Remove duplicate rows"), key=f"dedupe_{dataset_key}")
        missing = second.selectbox(t("Missing values"), list(MISSING_OPTIONS), key=f"missing_{dataset_key}",
                                   format_func=labels(MISSING_OPTIONS))
        dropped = third.multiselect(t("Remove columns"), list(table.columns), key=f"drop_{dataset_key}")
        options = {"drop_duplicates": dedupe, "missing": missing, "drop_columns": dropped}
        try:
            cleaned, report = clean_table(table, **options)
        except ValueError as exc:
            st.error(t(str(exc)))
            return table, {"drop_duplicates": False, "missing": "keep", "drop_columns": []}
        for line in report:
            st.caption(t(line))
        if report:
            st.download_button(t("Download cleaned table · CSV"), csv_bytes(cleaned),
                               "timbrelab_cleaned.csv", "text/csv", on_click="ignore")
    return cleaned, options


def show_relationships(table, dataset_key, label_hint):
    """Correlation matrix and a two-variable scatter plot."""
    numeric = [c for c in numeric_columns(table) if c not in identifier_columns(table)]
    with st.expander(t("Relationships between columns"), expanded=False):
        if len(numeric) < 2:
            st.info(t("At least two numeric columns are needed to show relationships."))
            return
        figure = insights.correlation_chart(table, numeric[:30])
        try:
            png = figure_png(figure)
        finally:
            plt.close(figure)
        st.image(png, width="stretch")
        st.download_button(t("Download correlation matrix · PNG"), png, "timbrelab_correlation.png",
                           "image/png", on_click="ignore")
        x_col, y_col, color_col = st.columns(3)
        x = x_col.selectbox(t("Horizontal axis"), numeric, index=0, key=f"scatter_x_{dataset_key}")
        y = y_col.selectbox(t("Vertical axis"), numeric, index=min(1, len(numeric) - 1), key=f"scatter_y_{dataset_key}")
        categories = [c for c in categorical_columns(table, table.columns)
                      if table[c].nunique() <= 20 and c not in identifier_columns(table)]
        default = categories.index(label_hint) + 1 if label_hint in categories else 0
        color = color_col.selectbox(t("Colour by"), ["(None)", *categories], index=default,
                                    key=f"scatter_color_{dataset_key}", format_func=formatter())
        # dict.fromkeys drops repeats: the same column on both axes must not duplicate it.
        columns = list(dict.fromkeys([x, y] + ([color] if color != "(None)" else [])))
        st.scatter_chart(table[columns].dropna(), x=x, y=y, color=None if color == "(None)" else color,
                         alt=t("Scatter plot of {y} against {x}").format(x=x, y=y))


def model_settings(task, model_name, dataset_key):
    """Hyperparameter controls; defaults reproduce the validated configuration."""
    values, degree = {}, 2
    spec = HYPERPARAMETERS.get(model_name, []) if task == "classification" else []
    if model_name == "polynomial":
        degree = st.slider(t("Polynomial degree"), 2, 5, 2, key=f"degree_{dataset_key}",
                           help=t("Degree 2 adds x², degree 3 adds x³, and so on."))
    if not spec:
        return values, degree
    with st.expander(t("Model settings (hyperparameters)")):
        st.caption(t("Defaults are the values used in the team's validated runs."))
        for item in spec:
            key = f"hp_{dataset_key}_{model_name}_{item['param']}"
            label, help_text = t(item["label"]), t(item["help"])
            if item["kind"] == "choice":
                values[item["param"]] = st.selectbox(label, item["options"], key=key, help=help_text)
            elif item["kind"] == "layers":
                values[item["param"]] = st.text_input(label, item["default"], key=key, help=help_text)
            elif item["kind"] == "float":
                values[item["param"]] = st.number_input(label, item["min"], item["max"], float(item["default"]),
                                                        key=key, help=help_text, format="%.4g")
            else:
                values[item["param"]] = int(st.number_input(label, item["min"], item["max"], int(item["default"]),
                                                            step=1, key=key, help=help_text))
    return values, degree


def comparable_models(task, features, table):
    names = list(MODELS[task].items())
    if task != "regression":
        return names
    numeric = len([f for f in features if f in numeric_columns(table)])
    allowed = {"simple_linear": numeric == len(features) == 1, "polynomial": numeric == len(features) == 1,
               "multiple_linear": len(features) >= 2}
    return [(label, name) for label, name in names if allowed[name]]


def main():
    """Build the music workspace and hand validated inputs to the backends."""
    st.set_page_config(page_title="TimbreLab Studio", page_icon="🎛️", layout="wide")
    status = show_header()
    next_stage = st.session_state.pop("next_stage", None)
    if next_stage:
        go_to(next_stage)
    import_tab, explore, configure, results, exports, guide = st.tabs(
        [t(stage) for stage in STAGES], key="studio_stage", on_change="rerun")
    with guide:
        show_guide()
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
        show_status(status)
        show_session(results, exports, None, None)
        return
    raw, content, filename, source = dataset["table"], dataset["content"], dataset["filename"], dataset["source"]
    suggested_target, suggested_task = dataset["suggested_target"], dataset["suggested_task"]
    separator, encoding = dataset["separator"], dataset["encoding"]
    # Dataset-specific keys prevent selections from a previous CSV leaking into a new one.
    dataset_key = run_fingerprint(content, {"separator": separator, "encoding": encoding})[:16]

    with explore:
        section_heading("02 / EXPLORE", "Look a little closer.",
                        "Every feature has a story. Explore the shape of your music.")
        st.caption(t(filename))
        missing = int(raw.isna().sum().sum())
        for col, label, value in zip(st.columns(4), ["Rows", "Columns", "Missing cells", "Duplicate rows"],
                                     [len(raw), len(raw.columns), missing, int(raw.duplicated().sum())]):
            col.metric(t(label), f"{value:,}")
        if "genre" in raw:
            st.metric(t("Genres"), raw["genre"].nunique())
            with st.expander(t("Clips per genre")):
                st.dataframe(raw["genre"].value_counts().rename_axis("Genre").reset_index(name="Clips"),
                             hide_index=True, width="stretch")
        show_dataset_audit(content)
        table, cleaning = show_cleaning(raw, dataset_key)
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
            if table.isna().any().any():
                st.caption(t("Missing values are included in the counts above."))
        with right:
            chart_target = suggested_target if suggested_target in table else ("genre" if "genre" in table else None)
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
        show_relationships(table, dataset_key, chart_target)
        with st.expander(t("Numeric summary")):
            numeric = table.select_dtypes(include="number")
            if numeric.empty:
                st.info(t("This table has no numeric columns. Import numeric predictors to configure an analysis."))
            else:
                st.dataframe(numeric.replace([np.inf, -np.inf], np.nan).describe().T, width="stretch")
        st.button(t("Configure analysis"), on_click=go_to, args=(STAGES[2],), icon=":material/tune:")

    language = st.session_state.get("language", "en")
    with configure:
        section_heading("03 / CONFIGURE", "Shape your experiment.")
        st.caption(t("Choose a music analysis task, then select the audio features to use."))
        task_index = list(TASKS.values()).index(suggested_task) if suggested_task in TASKS.values() else 0
        task_label = st.radio(t("Task"), list(TASKS), index=task_index, horizontal=True,
                              key=f"task_{dataset_key}", format_func=formatter())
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
            preferred_target = suggested_target if suggested_task == "regression" else "tempo_bpm"
        else:
            preferred_target = suggested_target if suggested_task == "classification" else "genre"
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
        if task in ("regression", "clustering") and "genre" in table:
            exclusions["genre"] = "Genre label: excluded from audio regression" if task == "regression" \
                else "Genre label: never used to form clusters"
        available = [c for c in table if c not in exclusions]
        if set(AUDIO_FEATURES).issubset(table.columns):
            available = [c for c in AUDIO_FEATURES if c in available] + [c for c in available if c not in AUDIO_FEATURES]
        numeric_available = [c for c in available if c in numeric_columns(table)]
        model_label = st.selectbox(t("Model"), list(MODELS[task]), key=f"model_{dataset_key}_{task}", format_func=formatter())
        model_name = MODELS[task][model_label]
        with st.expander(t("How this model works")):
            st.markdown(explain(model_name, language))
        # Target changes also reset feature defaults so an old target is never carried over.
        feature_key = f"features_{dataset_key}_{task}_{target}_{model_name}_{','.join(available)}"
        defaults = numeric_available[:1] if model_name in {"simple_linear", "polynomial"} else numeric_available
        if task == "classification" and target == "genre" and set(AUDIO_FEATURES).issubset(available):
            defaults = list(AUDIO_FEATURES)
        features = st.multiselect(t("Predictors"), available, default=defaults, key=feature_key,
                                  help=t("Numeric columns are used as they are; text columns with few distinct "
                                         "values are one-hot encoded."))
        encoded = categorical_columns(table, features)
        if encoded:
            st.caption(t("One-hot encoded text predictors: ") + ", ".join(encoded))
        hyperparameters, degree = model_settings(task, model_name, dataset_key)
        with st.expander(t("Data preparation (fitted on training rows only)")):
            prep_left, prep_right = st.columns(2)
            imputation = prep_left.selectbox(t("Fill missing numeric values with"), list(IMPUTATION),
                                             key=f"impute_{dataset_key}",
                                             format_func=labels(IMPUTATION_LABELS))
            scaling = prep_right.selectbox(t("Normalisation"), list(SCALING), key=f"scale_{dataset_key}",
                                           format_func=labels(SCALING_LABELS))
            st.caption(t("Missing text values take the most frequent category. Distance-based models "
                         "(KNN, SVM, K-means, neural network) need scaled features."))
        preparation = {"imputation": imputation, "scaling": scaling}
        k, group_column, cv_folds = 3, None, 0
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
            cv_folds = st.selectbox(t("Cross-validation on the training rows"), list(CV_LABELS),
                                    key=f"cv_{dataset_key}", format_func=labels(CV_LABELS),
                                    help=t("Repeats training on k folds of the training rows to measure how stable "
                                           "the score is. The test rows stay untouched."))
        errors, notices = validate_selection(table, task, target, features, model_name, identifiers, group_column, k)
        audio_schema = task == "classification" and target == "genre" and features == list(AUDIO_FEATURES)
        if audio_schema and "recording_id" in table and group_column != "recording_id":
            errors.append("Select recording_id to keep excerpts of each recording together.")
        if matching_audit(content) and task != "clustering" and group_column != "recording_id":
            errors.append("This GTZAN dataset requires recording_id grouping, including regression.")
        settings = {"task": task, "target": target, "features": features, "model_name": model_name,
                    "identifiers": identifiers, "group_column": group_column, "k": k if task == "clustering" else None,
                    "separator": separator, "encoding": encoding}
        options = {"cleaning": cleaning, "preparation": preparation, "hyperparameters": hyperparameters,
                   "cv_folds": cv_folds, "polynomial_degree": degree if model_name == "polynomial" else None}
        clear_stale_result(st.session_state, run_fingerprint(
            content, {**settings, **options, "source": source, "filename": filename}))
        comparison_fp = run_fingerprint(content, {**settings, **options, "model_name": None, "hyperparameters": None,
                                                  "source": source, "filename": filename})
        for message in notices:
            st.info(t(message))
        for message in errors:
            st.error(t(message))
        with st.expander(t("Excluded columns and reasons")):
            st.dataframe(pd.DataFrame([{"Column": c, "Reason": t(r)} for c, r in exclusions.items()],
                                      columns=["Column", "Reason"]), hide_index=True, width="stretch")
        configuration = {**settings, **options, "dataset_sha256": sha256(content).hexdigest(),
                         "source": source, "dataset_name": filename, "synthetic_example": dataset["synthetic"],
                         "row_count": len(table)}
        is_gtzan = matching_audit(content) is not None
        if is_gtzan:
            configuration["dataset_feature_version"] = "audio_v1"
        split_options = {"use_gtzan_split": True} if (
            is_gtzan and task == "classification" and target == "genre" and group_column == "recording_id") else {}
        run_column, compare_column = st.columns(2)
        run_clicked = run_column.button(t("Run analysis"), type="primary", disabled=bool(errors),
                                        icon=":material/graphic_eq:", width="stretch")
        if task == "clustering":
            compare_clicked = False
            scan_clicked = compare_column.button(t("Find a good k (2–10)"), disabled=bool(errors),
                                                 icon=":material/insights:", width="stretch")
        else:
            scan_clicked = False
            compare_clicked = compare_column.button(t("Compare all models"), disabled=bool(errors),
                                                    icon=":material/leaderboard:", width="stretch")
        if run_clicked:
            st.session_state.pop("result", None)
            try:
                with st.spinner(t("Running analysis…")):
                    if task == "clustering":
                        result = analysis.run_clustering(table.copy(), features, k, preparation=preparation,
                                                         label_column=target)
                    else:
                        extra = {"preparation": preparation, "cv_folds": cv_folds}
                        if task == "classification":
                            extra["hyperparameters"] = hyperparameters
                        if model_name == "polynomial":
                            extra["degree"] = degree
                        result = models.train_supervised(
                            table.copy(), task, target, features, model_name, group_column, **split_options, **extra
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
        if compare_clicked:
            candidates = comparable_models(task, features, table)
            try:
                with st.spinner(t("Training {count} models on the same split…").format(count=len(candidates))):
                    scores = models.compare_models(
                        table.copy(), task, target, features, [name for _, name in candidates], group_column,
                        degree, preparation=preparation, cv_folds=cv_folds, **split_options)
                scores.insert(0, "Model", [label for label, _ in candidates])
                scores = scores.drop(columns=["model_name"])
                metric = ("cv_accuracy_mean" if cv_folds else "accuracy") if task == "classification" \
                    else ("cv_r2_mean" if cv_folds else "r2")
                st.session_state["comparison"] = {"table": scores, "metric": metric, "fingerprint": comparison_fp}
                st.session_state["next_stage"] = STAGES[3]
                st.rerun()
            except ValueError as exc:
                st.error(t(str(exc)))
        if scan_clicked:
            try:
                with st.spinner(t("Running K-means for k = 2 to 10…")):
                    scan = analysis.scan_k(table.copy(), features, range(2, 11), preparation=preparation)
                st.session_state["k_scan"] = {"table": scan, "fingerprint": comparison_fp}
            except ValueError as exc:
                st.error(t(str(exc)))
        scan = st.session_state.get("k_scan")
        if task == "clustering" and scan and scan["fingerprint"] == comparison_fp:
            figure = insights.k_scan_chart(scan["table"])
            try:
                st.image(figure_png(figure), width="stretch")
            finally:
                plt.close(figure)
            best = scan["table"].sort_values("silhouette_score", ascending=False).iloc[0]
            st.caption(t("Look for the bend (elbow) in inertia and a high silhouette. Highest silhouette: k = {k}.")
                       .format(k=int(best["k"])))
    comparison = st.session_state.get("comparison")
    if comparison and comparison.get("fingerprint") != comparison_fp:
        comparison = None
    show_status(status, filename, table, st.session_state.get("result"))
    show_session(results, exports, configuration, table, comparison)


def show_session(results, exports, configuration, table, comparison=None):
    """Display the sample preview or trained result and its matching downloads."""
    preview = st.session_state.get("preview_sample", False)
    result = sample_session() if preview else st.session_state.get("result")
    with results:
        files = show_results(result, None if preview else table)
        if preview:
            st.button(t("Close sample preview"), on_click=lambda: st.session_state.update(preview_sample=False))
        comparison_files = show_comparison(comparison)
        show_wav_upload(result)
    with exports:
        show_exports(result, files, configuration, comparison_files)
    show_footer()


if __name__ == "__main__":
    main()

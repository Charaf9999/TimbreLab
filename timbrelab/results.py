"""Present a run and build an organized set of files from the same result."""

from io import BytesIO
import json
import logging
import pickle
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from timbrelab.i18n import t

from timbrelab import insights
from timbrelab.charts import figure_png, plt, result_chart
from timbrelab.contracts import MODELS
from timbrelab.studio import section_heading

METRIC_DETAILS = {
    "accuracy": ("Accuracy", "Share of predictions that match the actual label."),
    "macro_f1": ("Macro F1", "Balances precision and recall, giving each class equal weight."),
    "f1_macro": ("F1 macro", "Balances precision and recall, giving each class equal weight."),
    "precision_macro": ("Precision (macro)", "When the model predicts a class, how often it is right, averaged over classes."),
    "recall_macro": ("Recall (macro)", "Share of each class the model finds, averaged over classes."),
    "baseline_accuracy": ("Baseline accuracy", "Always predicting the most frequent class. A useful model must beat it."),
    "baseline_f1_macro": ("Baseline f1 macro", "F1 macro of the most-frequent-class baseline."),
    "mae": ("Mean absolute error", "Average prediction error in the target's units. Lower is better."),
    "rmse": ("Root mean squared error", "Like MAE but penalises large errors more. Lower is better."),
    "r2": ("R²", "Measures fit relative to predicting the average. Higher is better."),
    "baseline_mae": ("Baseline MAE", "Error when always predicting the training average."),
    "baseline_r2": ("Baseline R²", "R² of always predicting the training average (about 0)."),
    "silhouette": ("Silhouette score", "Measures how clearly separated the groups are. Higher is better."),
    "silhouette_score": ("Silhouette score", "Measures how clearly separated the groups are. Higher is better."),
    "n_clusters_found": ("Clusters found", "Number of non-empty groups."),
    "inertia": ("Inertia", "Sum of squared distances to the cluster centres. Lower means tighter groups."),
    "adjusted_rand_index": ("Adjusted Rand index", "Agreement between clusters and the known labels: 0 = chance, 1 = identical."),
    "normalized_mutual_info": ("Normalised mutual information", "How much the clusters tell you about the known labels (0 to 1)."),
    "cv_accuracy_mean": ("Cross-validated accuracy", "Mean ± standard deviation over the folds, computed on training rows only."),
    "cv_f1_macro_mean": ("Cross-validated F1 macro", "Mean ± standard deviation over the folds, computed on training rows only."),
    "cv_r2_mean": ("Cross-validated R²", "Mean ± standard deviation over the folds, computed on training rows only."),
    "cv_mae_mean": ("Cross-validated MAE", "Mean ± standard deviation over the folds, computed on training rows only."),
}
PERCENT_METRICS = {"accuracy", "baseline_accuracy", "precision_macro", "recall_macro", "cv_accuracy_mean"}


def csv_bytes(table):
    return table.to_csv(index=False).encode("utf-8-sig")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def format_metric(key, value, metrics):
    if not isinstance(value, (float, int, np.number)) or isinstance(value, bool):
        return "—" if value is None else str(value)
    percent = key in PERCENT_METRICS
    text = f"{value:.1%}" if percent else f"{value:.3g}"
    spread = metrics.get(key.replace("_mean", "_std")) if key.endswith("_mean") else None
    if spread is not None:
        text += f" ± {spread:.1%}" if percent else f" ± {spread:.2g}"
    return text


def sample_session():
    """Illustrative rows for a walkthrough of the results and downloads."""
    actual = ["jazz"] * 3 + ["rock"] * 3 + ["classical"] * 3
    predicted = ["jazz", "rock", "jazz", "rock", "rock", "jazz", "classical", "classical", "classical"]
    table = pd.DataFrame({"row_id": [f"sample-{i:02}" for i in range(1, 10)],
                          "actual": actual, "predicted": predicted})
    return {
        "predictions": table,
        "metrics": {"accuracy": float(table["actual"].eq(table["predicted"]).mean())},
        "metadata": {"task": "classification", "model_name": "illustrative_preview",
                     "settings": {}, "sample_preview": True},
    }


def _png(figure):
    if figure is None:
        return None
    try:
        return figure_png(figure)
    finally:
        plt.close(figure)


def _clustering_figures(table, result):
    """Layla's PCA and cluster-profile charts, computed on the analysed table."""
    from analysis import visualizations

    figures = {}
    for name, function in [("08-clusters-pca.png", visualizations.plot_clusters_pca),
                           ("09-cluster-profiles.png", visualizations.plot_cluster_profiles)]:
        try:
            figures[name] = _png(function(table, result))
        except Exception:  # a chart must never hide the result itself
            logging.getLogger(__name__).exception("Clustering chart failed")
            plt.close("all")
    return figures


def show_metrics(metrics):
    shown = [(k, v) for k, v in metrics.items() if not k.endswith("_std")]
    for offset in range(0, len(shown), 3):
        for column, (key, value) in zip(st.columns(3), shown[offset:offset + 3]):
            label, meaning = METRIC_DETAILS.get(key, (key.replace("_", " ").capitalize(), None))
            column.metric(t(label), format_metric(key, value, metrics), help=t(meaning))


def show_results(result, table=None):
    """Display a run; return {export filename: bytes} for its charts and tables."""
    section_heading("04 / RESULTS", "Let the data speak.",
                    "The scores, the patterns, and the details behind your session.")
    files = {}
    if result is None:
        st.info(t("Your results will appear here after you run a session in Configure. "
                "You can open a sample session from Import."))
        return files
    metadata, predictions = result["metadata"], result["predictions"]
    task = metadata["task"]
    if metadata.get("sample_preview"):
        st.info(t("Sample session · These example predictions are illustrative and separate from your imported data."))
    else:
        model = next((label for label, name in MODELS[task].items() if name == metadata["model_name"]),
                     metadata["model_name"])
        st.success(t("{task} session complete · {model}").format(task=t(task.title()), model=t(model)))
        st.caption(t(metadata.get("input", {}).get("dataset_name", "Current dataset")))
    for message in metadata.get("warnings") or []:
        st.warning(t(message), icon=":material/warning:")
    if result["metrics"]:
        show_metrics(result["metrics"])
    figure, explanation = result_chart(task, predictions)
    chart = _png(figure)
    if chart:
        files["04-result-chart.png"] = chart
        st.image(chart, width="stretch")
    st.caption(t(explanation))

    if task == "classification" and not metadata.get("sample_preview"):
        left, right = st.columns([1.4, 1])
        report = insights.per_class_report(predictions)
        with left:
            st.markdown(t("**Scores per class**"))
            st.dataframe(report, hide_index=True, width="stretch", column_config={
                "Precision": st.column_config.ProgressColumn(t("Precision"), min_value=0, max_value=1, format="%.2f"),
                "Recall": st.column_config.ProgressColumn(t("Recall"), min_value=0, max_value=1, format="%.2f"),
                "F1": st.column_config.ProgressColumn("F1", min_value=0, max_value=1, format="%.2f"),
            })
        with right:
            st.markdown(t("**Most frequent mistakes**"))
            st.dataframe(insights.top_confusions(predictions), hide_index=True, width="stretch")
        files["10-scores-per-class.csv"] = csv_bytes(report)
    if task == "regression":
        curve = _png(insights.fit_curve_chart(metadata.get("fit_curve"), predictions, metadata.get("target", "")))
        residuals = _png(insights.residual_chart(predictions))
        for name, png in [("11-fitted-curve.png", curve), ("12-residuals.png", residuals)]:
            if png:
                files[name] = png
        columns = st.columns(2) if curve and residuals else [st.container()]
        for column, (name, png) in zip(columns, [(n, p) for n, p in [("11-fitted-curve.png", curve),
                                                                     ("12-residuals.png", residuals)] if p]):
            with column:
                st.image(png, width="stretch")
    importance = _png(insights.importance_chart(metadata.get("feature_importance")))
    if importance:
        files["07-feature-importance.png"] = importance
        with st.expander(t("Which features mattered?"), expanded=True):
            st.image(importance, width="stretch")
            st.caption(t("Importance comes from the fitted model itself (tree impurity or linear coefficients). "
                         "It describes the model, not causality."))
    if task == "clustering" and table is not None and len(table) == len(predictions):
        figures = _clustering_figures(table, result)
        for name, png in figures.items():
            if png:
                files[name] = png
        pngs = [png for png in figures.values() if png]
        if pngs:
            st.markdown(t("**Cluster map and profiles** · K-means charts by Layla"))
            for column, png in zip(st.columns(len(pngs)), pngs):
                with column:
                    st.image(png, width="stretch")
        label = metadata.get("label_column") or metadata.get("input", {}).get("target")
        if label and label in table:
            st.markdown(t("**Known labels inside each cluster**"))
            crosstab = insights.cluster_label_table(table[label], predictions["cluster"])
            st.dataframe(crosstab, width="stretch")
            files["13-clusters-vs-labels.csv"] = crosstab.reset_index().to_csv(index=False).encode("utf-8-sig")
    with st.expander(t("Model and run details")):
        st.json(json_text(metadata))
    st.markdown(t("**Cluster assignments**" if task == "clustering" else "**Row-by-row predictions**"))
    st.caption(t("{count} rows · The CSV contains the full result.").format(count=f"{len(predictions):,}"))
    st.dataframe(predictions.head(200), hide_index=True, width="stretch", column_config={
        "row_id": t("Row ID"), "actual": t("Actual"), "predicted": t("Predicted"), "cluster": t("Cluster"),
    })
    prefix = "timbrelab_sample" if metadata.get("sample_preview") else "timbrelab"
    st.download_button(t("Download predictions · CSV"), csv_bytes(predictions),
                       f"{prefix}_predictions.csv", "text/csv", on_click="ignore")
    st.button(t("Open Export"), on_click=lambda: st.session_state.update(studio_stage=t("Export")),
              icon=":material/arrow_forward:")
    return files


def show_comparison(comparison):
    """Display the all-models comparison run from Configure; return its export files."""
    if not comparison:
        return {}
    table, metric = comparison["table"], comparison["metric"]
    st.divider()
    st.markdown(t("**Model comparison**"))
    st.caption(t("Every model was trained and tested on exactly the same rows, with the same preparation. "
                 "Pick a model on validation evidence, then confirm it once on the test rows."))
    best = table.sort_values(metric, ascending=metric in ("mae", "rmse")).iloc[0]
    st.success(t("Best on {metric}: {model} ({value:.3f})").format(metric=metric, model=t(best["Model"]),
                                                                 value=best[metric]))
    chart = _png(insights.comparison_chart(table, metric))
    if chart:
        st.image(chart, width="stretch")
    st.dataframe(table, hide_index=True, width="stretch")
    return {"14-model-comparison.csv": csv_bytes(table), **({"15-model-comparison.png": chart} if chart else {})}


def make_export_bundle(result, chart, extras=None):
    metadata = result["metadata"]
    preview = metadata.get("sample_preview", False)
    metrics = pd.DataFrame(list(result["metrics"].items()), columns=["metric", "value"])
    files = {
        "02-predictions.csv": csv_bytes(result["predictions"]),
        "03-metrics.csv": csv_bytes(metrics),
        "05-session-details.json": json_text(metadata).encode("utf-8"),
    }
    if chart:
        files["04-result-chart.png"] = chart
    files.update({name: data for name, data in (extras or {}).items() if data})
    model_error = False
    if "pipeline" in result:
        try:
            buffer = BytesIO()
            joblib.dump({"pipeline": result["pipeline"], "metadata": metadata}, buffer)
            files["06-fitted-model.joblib"] = buffer.getvalue()
        except (TypeError, ValueError, AttributeError, pickle.PicklingError):
            model_error = True
    summary = [
        "TimbreLab | Sample session" if preview else "TimbreLab | Analysis session",
        "",
        "Illustrative example predictions for learning the interface." if preview
        else f"Dataset: {metadata.get('input', {}).get('dataset_name', 'Current dataset')}",
        f"Task: {metadata['task'].title()}",
        f"Result rows: {len(result['predictions']):,}",
        "",
        "Start with 02-predictions.csv to see the results row by row.",
        "03-metrics.csv contains the scores returned for this session.",
    ]
    if chart:
        summary.append("04-result-chart.png is ready to insert into a report or slides.")
    summary.append("05-session-details.json records the model, preparation and settings.")
    if "06-fitted-model.joblib" in files:
        summary.append("06-fitted-model.joblib contains the fitted Python pipeline and metadata. Only load trusted model files.")
    if model_error:
        summary.append("The fitted model could not be serialized by this backend.")
    extra_names = sorted(name for name in files if name[:2].isdigit() and int(name[:2]) >= 7)
    if extra_names:
        summary.append("Additional charts and tables: " + ", ".join(extra_names) + ".")
    files["01-start-here.txt"] = ("\n".join(summary) + "\n").encode("utf-8")
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zip_file:
        for name, data in sorted(files.items()):
            zip_file.writestr(name, data)
    return archive.getvalue(), files, model_error


EXPORT_OPTIONS = [
    ("02-predictions.csv", "Predictions", "Open the rows in Excel or another spreadsheet.", "text/csv"),
    ("03-metrics.csv", "Scores", "Keep the evaluation numbers for your report.", "text/csv"),
    ("04-result-chart.png", "Chart", "Insert the visualization into slides or a report.", "image/png"),
    ("05-session-details.json", "Session details", "Keep a record of what ran.", "application/json"),
    ("06-fitted-model.joblib", "Fitted model", "Reuse the trained pipeline in Python.", "application/octet-stream"),
]


def show_exports(result, files, configuration, comparison_files=None):
    section_heading("05 / EXPORT", "Take your discoveries with you.",
                    "Save the story of your session, ready for your next idea.")
    files = dict(files or {})
    chart = files.pop("04-result-chart.png", None)
    if result is None and not comparison_files:
        st.info(t("Run an analysis or preview the sample session to unlock a result pack."))
    elif result is not None:
        preview = result["metadata"].get("sample_preview", False)
        archive, bundle, model_error = make_export_bundle(result, chart, {**files, **(comparison_files or {})})
        prefix = "timbrelab_sample_session" if preview else "timbrelab_session"
        with st.container(border=True):
            st.markdown(t("**Sample session pack**" if preview else "**Complete session pack**"))
            st.caption(t("One ZIP with a Start Here guide, predictions, scores, session details and any available chart or fitted model."))
            st.download_button(t("Download session pack · ZIP"), archive, f"{prefix}.zip", "application/zip",
                               type="primary", icon=":material/download:", on_click="ignore")
        st.markdown(t("**Download individual files**"))
        available = [option for option in EXPORT_OPTIONS if option[0] in bundle]
        for offset in range(0, len(available), 3):
            for column, (name, label, description, mime) in zip(st.columns(3), available[offset:offset + 3]):
                with column, st.container(border=True):
                    st.markdown(t(f"**{label}**"))
                    st.caption(t(description))
                    st.download_button(t("Get {format}").format(format=name.rsplit('.', 1)[-1].upper()), bundle[name],
                                       f"{prefix}_{name[3:]}", mime, key=f"export_{name}", on_click="ignore")
        extra = sorted(name for name in bundle if name[:2].isdigit() and int(name[:2]) >= 7)
        if extra:
            with st.expander(t("More charts and tables ({count})").format(count=len(extra))):
                for name in extra:
                    mime = "image/png" if name.endswith(".png") else "text/csv"
                    st.download_button(name[3:], bundle[name], f"{prefix}_{name[3:]}", mime,
                                       key=f"export_{name}", on_click="ignore", icon=":material/download:")
        if model_error:
            st.warning(t("This fitted model could not be saved. You can still download the results and scores."))
    if comparison_files and result is None:
        with st.container(border=True):
            st.markdown(t("**Model comparison**"))
            for name, data in comparison_files.items():
                mime = "image/png" if name.endswith(".png") else "text/csv"
                st.download_button(name[3:], data, f"timbrelab_{name[3:]}", mime, key=f"export_{name}",
                                   on_click="ignore", icon=":material/download:")
    if configuration:
        with st.expander(t("Current analysis setup")):
            st.caption(t("Save your current choices, including the target and predictors, before running an analysis."))
            st.download_button(t("Download analysis configuration · JSON"), json_text(configuration),
                               "timbrelab_configuration.json", "application/json", on_click="ignore")

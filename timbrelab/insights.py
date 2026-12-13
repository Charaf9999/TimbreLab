"""Extra charts and tables that explain a result, in the studio's visual style.

Every chart function returns a matplotlib figure (or None); callers convert it to
PNG with figure_png so the same image is displayed and exported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from timbrelab.charts import ACCENT, DIVERGING, HIGHLIGHT, INK, MUTED, SURFACE, plt, studio_axes
from timbrelab.i18n import t

TEXT = INK


def per_class_report(predictions: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall, F1 and support for every class of a classification run."""
    actual = predictions["actual"].astype(str)
    predicted = predictions["predicted"].astype(str)
    report = classification_report(actual, predicted, output_dict=True, zero_division=0)
    rows = [{"Class": label, "Precision": values["precision"], "Recall": values["recall"],
             "F1": values["f1-score"], "Support": int(values["support"])}
            for label, values in report.items() if isinstance(values, dict) and label not in (
                "macro avg", "weighted avg")]
    return pd.DataFrame(rows).sort_values("F1", ascending=False, ignore_index=True)


def top_confusions(predictions: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    """The most frequent actual→predicted mistakes, useful for error analysis."""
    wrong = predictions.loc[predictions["actual"].astype(str) != predictions["predicted"].astype(str)]
    if wrong.empty:
        return pd.DataFrame(columns=["Actual", "Predicted", "Rows"])
    counts = wrong.groupby([wrong["actual"].astype(str), wrong["predicted"].astype(str)]).size()
    counts = counts.sort_values(ascending=False).head(limit).reset_index()
    counts.columns = ["Actual", "Predicted", "Rows"]
    return counts


def importance_chart(importance: dict | None, limit: int = 15):
    if not importance or not importance.get("features"):
        return None
    names = importance["features"][:limit][::-1]
    values = importance["values"][:limit][::-1]
    fig, ax = studio_axes()
    fig.set_size_inches(7.5, max(3.2, len(names) * 0.32 + 1.2))
    ax.barh(names, values, color=ACCENT)
    label = t("Mean decrease in impurity") if importance["kind"] == "impurity_importance" \
        else t("Mean absolute coefficient (scaled features)")
    ax.set(xlabel=label, title=t("Which features the model relied on"))
    return fig


def fit_curve_chart(curve: dict | None, predictions: pd.DataFrame, target: str):
    """Scatter of the held-out rows with the fitted line or polynomial curve."""
    if not curve:
        return None
    x = np.array([np.nan if v is None else v for v in curve["test_x"]], dtype=float)
    y = pd.to_numeric(predictions["actual"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    fig, ax = studio_axes()
    ax.scatter(x[keep], y[keep], color=ACCENT, alpha=.7, s=22, label=t("Test rows"))
    ax.plot(curve["x"], curve["y"], color=HIGHLIGHT, linewidth=2.2, label=t("Fitted model"))
    ax.set(xlabel=curve["feature"], ylabel=target, title=t("Fitted line or curve"))
    legend = ax.legend(frameon=False)
    for text in legend.get_texts():
        text.set_color(MUTED)
    return fig


def residual_chart(predictions: pd.DataFrame):
    actual = pd.to_numeric(predictions["actual"], errors="coerce").to_numpy(dtype=float)
    predicted = pd.to_numeric(predictions["predicted"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(actual) & np.isfinite(predicted)
    if not keep.any():
        return None
    fig, ax = studio_axes()
    ax.axhline(0, color=HIGHLIGHT, linestyle="--")
    ax.scatter(predicted[keep], actual[keep] - predicted[keep], color=ACCENT, alpha=.7, s=22)
    ax.set(xlabel=t("Predicted value"), ylabel=t("Residual (actual − predicted)"),
           title=t("Residuals: no visible pattern means the model captured the trend"))
    return fig


def comparison_chart(table: pd.DataFrame, metric: str):
    if table is None or table.empty or metric not in table:
        return None
    data = table.sort_values(metric)
    fig, ax = studio_axes()
    fig.set_size_inches(7.5, max(3.2, len(data) * 0.42 + 1.2))
    colors = [HIGHLIGHT if i == len(data) - 1 else ACCENT for i in range(len(data))]
    if metric in ("mae", "rmse"):
        colors = colors[::-1]
    ax.barh(data["Model"], data[metric], color=colors)
    for y, value in enumerate(data[metric]):
        ax.text(value, y, f" {value:.3f}", va="center", color=TEXT, fontsize=8)
    title = t("Cross-validated on the training rows") if metric.startswith("cv_") \
        else t("Scored on the same held-out test rows")
    ax.set(xlabel=metric, title=title)
    return fig


def k_scan_chart(scan: pd.DataFrame | None):
    if scan is None or scan.empty:
        return None
    fig, ax = studio_axes()
    ax.plot(scan["k"], scan["inertia"], marker="o", color=ACCENT, label=t("Inertia (elbow)"))
    ax.set(xlabel="k", ylabel=t("Inertia"), title=t("Choosing k: elbow and silhouette"))
    second = ax.twinx()
    second.plot(scan["k"], scan["silhouette_score"], marker="s", color=HIGHLIGHT, label=t("Silhouette score"))
    second.tick_params(colors=MUTED)
    second.set_ylabel(t("Silhouette score"), color=MUTED)
    for spine in second.spines.values():
        spine.set_visible(False)
    lines = ax.get_lines() + second.get_lines()
    legend = ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper center")
    for text in legend.get_texts():
        text.set_color(MUTED)
    return fig


def correlation_chart(table: pd.DataFrame, columns: list[str]):
    """Pearson correlation between numeric columns."""
    if len(columns) < 2:
        return None
    corr = table[columns].replace([np.inf, -np.inf], np.nan).corr()
    size = max(4.5, len(columns) * 0.45 + 1.5)
    fig, ax = studio_axes()
    fig.set_size_inches(min(size + 1.5, 12), min(size, 11))
    image = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(columns)), columns, fontsize=7)
    if len(columns) <= 12:
        for row, col in np.ndindex(corr.shape):
            ax.text(col, row, f"{corr.iat[row, col]:.2f}", ha="center", va="center", fontsize=7,
                    color=SURFACE if corr.iat[row, col] > .45 else TEXT)
    colorbar = fig.colorbar(image, ax=ax, fraction=.04)
    colorbar.ax.tick_params(colors=MUTED)
    ax.set_title(t("Correlation between numeric columns"), loc="left", color=TEXT)
    return fig


def cluster_label_table(labels: pd.Series, clusters: pd.Series) -> pd.DataFrame:
    """How the known labels are spread across clusters (counts)."""
    return pd.crosstab(clusters.rename("Cluster"), labels.astype(str).rename("Label"))

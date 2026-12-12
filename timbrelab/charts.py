"""Initial UI exploration chart, independent of the future model figures."""

from io import BytesIO
from timbrelab.i18n import t

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

# Console palette: grey marks, one orange highlight, ink text on a light panel.
ACCENT = "#6b6a64"
HIGHLIGHT = "#ff5a1f"
SURFACE = "#f5f4f0"
INK = "#1c1c1b"
MUTED = "#5f5e59"
HEATMAP = LinearSegmentedColormap.from_list("timbrelab", [SURFACE, "#a9a69e", INK])
DIVERGING = LinearSegmentedColormap.from_list("timbrelab-diverging", [HIGHLIGHT, SURFACE, INK])


def studio_axes():
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained", facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color("#b9b6ae")
    return fig, ax


def exploration_chart(table, column):
    fig, ax = studio_axes()
    values = table[column].dropna()
    if values.empty:
        ax.text(0.5, 0.5, t("No values to display"), ha="center", color=INK, transform=ax.transAxes)
    elif values.dtype.kind in "iuf":
        values = values[np.isfinite(values)]
        ax.hist(values, bins=min(20, max(1, values.nunique())), color=ACCENT, edgecolor=SURFACE)
        ax.set_ylabel(t("Rows"))
    else:
        counts = values.astype(str).value_counts().head(15)
        ax.barh(counts.index[::-1], counts.values[::-1], color=ACCENT)
        ax.set_ylabel(column)
        ax.set_xlabel(t("Rows"))
    if values.dtype.kind in "iuf":
        ax.set_xlabel(column)
    ax.set_title(t(f"{column} · distribution"), loc="left", pad=12, color=INK)
    return fig


def result_chart(task, predictions):
    """Plot the rows returned by the backend for the current task."""
    fig, ax = studio_axes()
    if task == "classification":
        actual = predictions["actual"].astype("string").fillna("(missing)")
        predicted = predictions["predicted"].astype("string").fillna("(missing)")
        counts = pd.concat([actual, predicted]).value_counts()
        labels = counts.index.tolist()
        if len(labels) <= 10:
            matrix = pd.crosstab(actual, predicted).reindex(index=labels, columns=labels, fill_value=0)
            values = matrix.to_numpy()
            fig.set_size_inches(7.5, max(3.5, len(labels) * .46 + 1.5))
            ax.imshow(values, cmap=HEATMAP, aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            for row, col in np.ndindex(values.shape):
                color = SURFACE if values[row, col] > values.max() * .57 else INK
                ax.text(col, row, str(values[row, col]), ha="center", va="center", color=color)
            ax.set(xlabel=t("Predicted label"), ylabel=t("Actual label"), title=t("Where the labels matched"))
            explanation = "Read across an actual label to see what the model predicted. The diagonal shows correct predictions."
        else:
            correct = int((actual == predicted).sum())
            ax.barh(["Matched", "Different"], [correct, len(actual) - correct], color=[HIGHLIGHT, ACCENT])
            ax.set(xlabel=t("Rows"), title=t("Label matches across all classes"))
            explanation = "This summary combines all classes. See the prediction table for individual labels."
    elif task == "regression":
        actual = pd.to_numeric(predictions["actual"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        predicted = pd.to_numeric(predictions["predicted"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(actual) & np.isfinite(predicted)
        if not finite.any():
            plt.close(fig)
            return None, "The chart needs at least one row with two finite numeric values."
        actual, predicted = actual[finite], predicted[finite]
        low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        ax.plot([low, high], [low, high], color=HIGHLIGHT, linestyle="--")
        ax.scatter(actual, predicted, color=ACCENT, alpha=.75, s=23)
        ax.set(xlabel=t("Actual value"), ylabel=t("Predicted value"), title=t("Actual vs. predicted"))
        explanation = "Points closer to the orange line are closer to the actual values."
    else:
        counts = predictions["cluster"].astype("string").fillna("(missing)").value_counts()
        shown = counts.head(15).iloc[::-1]
        ax.barh(shown.index, shown.values, color=ACCENT)
        ax.set(xlabel=t("Rows"), ylabel=t("Cluster"), title=t("Rows per cluster"))
        explanation = "The bars show how many rows landed in each group."
        if len(counts) > 15:
            explanation += " The chart shows the 15 largest groups."
    return fig, explanation


def figure_png(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    return buffer.getvalue()

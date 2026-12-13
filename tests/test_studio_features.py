"""Data sources, cleaning, preparation options, validation and comparison features."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from analysis import run_clustering, scan_k
from models.catalog import ALGORITHMS, HYPERPARAMETERS, coerce_hyperparameters
from models.supervised import AUDIO_FEATURES, compare_models, train_supervised
from timbrelab import sources
from timbrelab.contracts import MODELS
from timbrelab.data import clean_table, feature_exclusions, validate_selection
from timbrelab.results import make_export_bundle

ROOT = Path(__file__).resolve().parents[1]
GTZAN = pd.read_csv(ROOT / "data/examples/gtzan_features.csv")


def make_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()


def choose_example(app, label):
    app.selectbox(key="example_choice").set_value(label).run()
    assert not app.exception
    return app


def widget(collection, label):
    return next(item for item in collection if item.label == label)


# ---------- backend ----------

def test_default_options_reproduce_the_validated_gtzan_scores():
    result = train_supervised(GTZAN, "classification", "genre", list(AUDIO_FEATURES), "random_forest",
                              "recording_id", use_gtzan_split=True)
    assert result["metrics"]["accuracy"] == pytest.approx(0.64)
    assert result["metrics"]["f1_macro"] == pytest.approx(0.6332, abs=1e-4)
    assert result["metadata"]["preparation"] == {"imputation": "median", "scaling": "auto"}
    assert result["metadata"]["feature_importance"]["kind"] == "impurity_importance"


def test_cross_validation_uses_training_rows_and_keeps_groups():
    result = train_supervised(GTZAN, "classification", "genre", list(AUDIO_FEATURES), "svm",
                              "recording_id", use_gtzan_split=True, cv_folds=3)
    assert len(result["metadata"]["cv_scores"]["accuracy"]) == 3
    assert 0 < result["metrics"]["cv_accuracy_mean"] < 1
    # The held-out score is unchanged by enabling cross-validation.
    plain = train_supervised(GTZAN, "classification", "genre", list(AUDIO_FEATURES), "svm",
                             "recording_id", use_gtzan_split=True)
    assert result["metrics"]["accuracy"] == plain["metrics"]["accuracy"]
    with pytest.raises(ValueError):
        train_supervised(GTZAN, "classification", "genre", list(AUDIO_FEATURES), "svm", cv_folds=1)


def test_hyperparameters_are_applied_and_validated():
    result = train_supervised(GTZAN, "classification", "genre", list(AUDIO_FEATURES), "knn", "recording_id",
                              use_gtzan_split=True, hyperparameters={"n_neighbors": 9, "weights": "distance"})
    assert result["pipeline"].named_steps["model"].n_neighbors == 9
    assert coerce_hyperparameters("random_forest", {"max_depth": 0}) == {"max_depth": None}
    assert coerce_hyperparameters("neural_network", {"hidden_layer_sizes": "64, 32"}) == {"hidden_layer_sizes": (64, 32)}
    for bad in [{"unknown": 1}, {"n_neighbors": 0}, {"weights": "nearest"}]:
        with pytest.raises(ValueError):
            coerce_hyperparameters("knn", bad)
    for name in [*MODELS["classification"].values(), *MODELS["regression"].values(), "kmeans"]:
        assert name in ALGORITHMS
    assert all(name in HYPERPARAMETERS for name in MODELS["classification"].values())


def test_neural_network_convergence_is_reported_not_hidden():
    result = train_supervised(GTZAN, "classification", "genre", list(AUDIO_FEATURES), "neural_network",
                              "recording_id", use_gtzan_split=True)
    assert any("converg" in message for message in result["metadata"]["warnings"])


@pytest.mark.parametrize("scaling", ["standard", "minmax", "robust", "none"])
def test_scaling_and_imputation_choices(scaling):
    table = GTZAN.copy()
    table.loc[::7, "tempo_bpm"] = np.nan
    result = train_supervised(table, "classification", "genre", list(AUDIO_FEATURES), "logistic_regression",
                              "recording_id", preparation={"imputation": "mean", "scaling": scaling})
    steps = result["pipeline"].named_steps["preprocessing"].named_steps
    assert steps["imputer"].strategy == "mean"
    assert ("scaler" in steps) == (scaling != "none")


def test_text_predictors_are_one_hot_encoded():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"size": rng.normal(size=80), "colour": np.tile(["red", "blue", None, "green"], 20),
                          "label": np.tile(["a", "b"], 40)})
    table["size"] += (table["label"] == "a") * 2
    assert "colour" not in feature_exclusions(table, "label", [])
    result = train_supervised(table, "classification", "label", ["size", "colour"], "decision_tree")
    names = result["metadata"]["feature_importance"]["features"]
    assert {"size", "colour_red", "colour_blue", "colour_green"} <= set(names)
    with pytest.raises(ValueError):
        train_supervised(table, "regression", "size", ["colour"], "simple_linear")
    ids = pd.DataFrame({"name": [f"n{i}" for i in range(50)], "y": range(50)})
    assert "too many" in feature_exclusions(ids, "y", [])["name"]


def test_regression_metrics_and_fitted_curve():
    tips = pd.read_csv(ROOT / "data/examples/basma_regression_demo.csv")
    result = train_supervised(tips, "regression", "tip", ["bill"], "polynomial", degree=3, cv_folds=5)
    assert {"mae", "rmse", "r2", "cv_r2_mean"} <= set(result["metrics"])
    curve = result["metadata"]["fit_curve"]
    assert curve["feature"] == "bill" and len(curve["x"]) == len(curve["y"]) == 120
    assert len(curve["test_x"]) == len(result["predictions"])


def test_compare_models_uses_one_split_for_every_model():
    table = compare_models(GTZAN, "classification", "genre", list(AUDIO_FEATURES),
                           ["gaussian_nb", "random_forest"], "recording_id", use_gtzan_split=True)
    assert table.set_index("model_name").loc["random_forest", "accuracy"] == pytest.approx(0.64)
    assert "warnings" in table.columns


def test_clustering_label_agreement_and_k_scan():
    iris = sources._sklearn_table("iris")
    features = [c for c in iris if c != "species"]
    result = run_clustering(iris, features, 3, label_column="species")
    assert 0.4 < result["metrics"]["adjusted_rand_index"] <= 1
    assert result["metrics"]["inertia"] > 0
    scan = scan_k(iris, features, range(2, 6))
    assert scan["k"].tolist() == [2, 3, 4, 5]
    assert scan["inertia"].is_monotonic_decreasing


def test_cleaning_options():
    table = pd.DataFrame({"a": [1, 1, 2, np.nan], "b": ["x", "x", "y", "z"], "c": [0, 0, 1, 1]})
    cleaned, report = clean_table(table, drop_duplicates=True, missing="drop_rows", drop_columns=["c"])
    assert cleaned.columns.tolist() == ["a", "b"] and len(cleaned) == 2 and len(report) == 3
    with pytest.raises(ValueError):
        clean_table(table.iloc[3:], missing="drop_rows")


def test_validation_accepts_text_predictors_without_float_conversion():
    table = pd.DataFrame({"x": [1., 2., 3., 4., 5., 6.], "kind": list("ababab"), "y": list("ppqqpq")})
    errors, _ = validate_selection(table, "classification", "y", ["x", "kind"], "svm", [])
    assert errors == []


# ---------- data sources ----------

@pytest.mark.parametrize("label", list(sources.BUILT_IN))
def test_every_built_in_dataset_loads(label):
    content, name = sources.built_in_csv(label)
    table = pd.read_csv(BytesIO(content))
    target = sources.BUILT_IN[label][2]
    assert target in table.columns and len(table) > 5 and name.endswith(".csv")


def test_url_loader_rejects_unsafe_or_html_sources():
    for bad in ["", "ftp://example.org/a.csv", "file:///etc/passwd", "not a url"]:
        with pytest.raises(ValueError):
            sources.fetch_url_csv(bad)

    class Response(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("timbrelab.sources.urlopen", return_value=Response(b"<!DOCTYPE html><html></html>")):
        with pytest.raises(ValueError, match="web page"):
            sources.fetch_url_csv("https://example.org/data")
    with patch("timbrelab.sources.urlopen", return_value=Response(b"a,b\n1,2\n")) as opened:
        content, name = sources.fetch_url_csv("https://github.com/owner/repo/blob/main/data/file.csv")
        assert content == b"a,b\n1,2\n" and name == "file.csv"
        assert opened.call_args.args[0].full_url.startswith("https://raw.githubusercontent.com/owner/repo/main/")


# ---------- interface ----------

def test_gtzan_run_with_cross_validation_shows_insights_and_exports_them():
    app = choose_example(make_app(), "GTZAN music genres (999 real clips)")
    widget(app.selectbox, "Model").set_value("Random Forest").run()
    widget(app.selectbox, "Cross-validation on the training rows").set_value(3).run()
    widget(app.button, "Run analysis").click().run()
    assert not app.exception
    result = app.session_state["result"]
    assert result["metrics"]["accuracy"] == pytest.approx(0.64)
    assert result["metadata"]["cv_folds"] == 3
    assert any("±" in metric.value for metric in app.metric)
    assert any(text.value == "**Scores per class**" for text in app.markdown)


def test_compare_all_models_from_the_interface():
    app = choose_example(make_app(), "Restaurant tips (regression)")
    assert widget(app.radio, "Task").value == "Regression"
    assert widget(app.selectbox, "Target column").value == "tip"
    widget(app.button, "Compare all models").click().run()
    assert not app.exception
    comparison = app.session_state["comparison"]["table"]
    # Only one numeric predictor is selected by default: simple and polynomial apply.
    assert comparison["Model"].tolist() == ["Simple linear regression", "Polynomial regression"]


def test_clustering_on_iris_with_label_and_k_scan():
    app = choose_example(make_app(), "Iris flowers (scikit-learn)")
    widget(app.radio, "Task").set_value("Clustering").run()
    assert widget(app.selectbox, "Known label to exclude (optional)").value == "species"
    widget(app.button, "Find a good k (2–10)").click().run()
    assert not app.exception and len(app.session_state["k_scan"]["table"]) == 9
    widget(app.button, "Run analysis").click().run()
    assert not app.exception
    assert "adjusted_rand_index" in app.session_state["result"]["metrics"]


def test_created_table_and_cleaning_feed_the_analysis():
    app = make_app()
    app.radio(key="data_source").set_value("Create a table").run()
    assert not app.exception
    assert widget(app.radio, "Task").value == "Clustering"
    widget(app.button, "Run analysis").click().run()
    assert not app.exception
    assert len(app.session_state["result"]["predictions"]) == len(sources.STARTER_TABLE)


def test_export_bundle_contains_extra_charts():
    result = train_supervised(GTZAN, "classification", "genre", list(AUDIO_FEATURES), "random_forest",
                              "recording_id", use_gtzan_split=True)
    bundle, files, _ = make_export_bundle(result, None, {"07-feature-importance.png": b"png",
                                                         "10-scores-per-class.csv": b"a,b"})
    with ZipFile(BytesIO(bundle)) as archive:
        names = archive.namelist()
        assert "07-feature-importance.png" in names and "10-scores-per-class.csv" in names
        assert "07-feature-importance.png" in archive.read("01-start-here.txt").decode()


def test_scatter_with_same_column_on_both_axes_does_not_crash():
    app = make_app()
    y = next(box for box in app.selectbox if box.key and box.key.startswith("scatter_y_"))
    x = next(box for box in app.selectbox if box.key and box.key.startswith("scatter_x_"))
    y.set_value(x.value).run()
    assert not app.exception

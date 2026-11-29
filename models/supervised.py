"""Préparation, entraînement et évaluation des modèles supervisés de TimbreLab.

Le prétraitement est ajusté uniquement sur les données d'entraînement.
Pour GTZAN, recording_id protège contre les doublons entre train et test.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold,
                                     StratifiedKFold, cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from audio.random_forest import make_random_forest, recording_split
from audio.schema import FEATURE_COLUMNS as AUDIO_FEATURES, FEATURE_VERSION
from models.catalog import coerce_hyperparameters
from models.preparation import (as_model_input, build_preprocessing, normalise_preparation,
                                prepared_feature_names, split_feature_types)

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Charaf peut enregistrer ici sa factory Random Forest avec register_classifier().
CLASSIFIERS: dict[str, Callable[[], BaseEstimator]] = {
    "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
    "gaussian_nb": lambda: GaussianNB(),
    "svm": lambda: SVC(kernel="rbf", random_state=RANDOM_STATE),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5),
    "neural_network": lambda: MLPClassifier(
        hidden_layer_sizes=(32,), max_iter=1000, random_state=RANDOM_STATE
    ),
    "random_forest": make_random_forest,
}
CLASSIFIER_ALIASES = {"gaussian_naive_bayes": "gaussian_nb", "mlp": "neural_network"}
REGRESSORS = {"linear_simple", "linear_multiple", "multiple_linear", "polynomial", "simple_linear"}


def register_classifier(name: str, factory: Callable[[], BaseEstimator]) -> None:
    """Enregistrer un classifieur externe, notamment le Random Forest de Charaf."""
    if not isinstance(name, str) or not name:
        raise ValueError("Le nom du classifieur ne doit pas être vide.")
    if not callable(factory):
        raise ValueError("factory doit être une fonction qui retourne un estimateur.")
    CLASSIFIERS[name] = factory


def _validated_data(table, task, target, features, group_column, model_name, degree):
    if not isinstance(table, pd.DataFrame):
        raise ValueError("table doit être un DataFrame pandas.")
    if task not in ("classification", "regression"):
        raise ValueError("task doit être 'classification' ou 'regression'.")
    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError("Choisissez au moins une caractéristique numérique.")
    features = list(features)
    if len(features) != len(set(features)):
        raise ValueError("La liste des caractéristiques contient des doublons.")
    if target not in table.columns:
        raise ValueError(f"Colonne cible introuvable : {target}.")
    if any(f not in table.columns for f in features):
        raise ValueError("Caractéristiques introuvables : " + ", ".join(
            str(f) for f in features if f not in table.columns
        ))
    if target in features or any(f in ("clip_id", "recording_id", "row_id") for f in features):
        raise ValueError("La cible et les identifiants ne doivent pas être des prédicteurs.")
    _, categorical = split_feature_types(table, features)
    if categorical and model_name in ("linear_simple", "simple_linear", "polynomial"):
        raise ValueError("Les régressions simple et polynomiale exigent une caractéristique numérique.")
    if task == "classification" and model_name not in CLASSIFIERS and model_name not in CLASSIFIER_ALIASES:
        raise ValueError(f"Modèle de classification inconnu : {model_name}.")
    if task == "regression" and model_name not in REGRESSORS:
        raise ValueError(f"Modèle de régression inconnu : {model_name}.")
    if model_name in ("linear_simple", "simple_linear") and len(features) != 1:
        raise ValueError("La régression linéaire simple nécessite exactement 1 caractéristique.")
    if model_name in ("linear_multiple", "multiple_linear") and len(features) < 2:
        raise ValueError("La régression multiple nécessite au moins 2 caractéristiques.")
    if model_name == "polynomial":
        if len(features) != 1:
            raise ValueError("La régression polynomiale nécessite exactement 1 caractéristique.")
        if not isinstance(degree, int) or not (2 <= degree <= 5):
            raise ValueError("Le degré polynomial doit être un entier de 2 à 5.")

    if group_column is None and target == "genre" and "recording_id" in table.columns:
        group_column = "recording_id"
    if group_column is not None and group_column not in table.columns:
        raise ValueError(f"Colonne de regroupement introuvable : {group_column}.")

    # Conserver les indices originaux pour retrouver la ligne d'où vient le résultat.
    work = table.copy()
    work["__row_id__"] = table["clip_id"].to_numpy() if "clip_id" in table else table.index.to_numpy()
    count_before = len(work)
    work = work.dropna(subset=[target]).reset_index(drop=True)
    if work.empty or len(work) < 6:
        raise ValueError("Données insuffisantes après suppression des cibles manquantes (6 lignes minimum).")
    if task == "regression":
        if not pd.api.types.is_numeric_dtype(work[target]):
            raise ValueError("La cible de régression doit être numérique.")
        if not np.isfinite(work[target].astype(float)).all():
            raise ValueError("La cible de régression contient des valeurs infinies ou invalides.")
    elif work[target].nunique() < 2:
        raise ValueError("La classification nécessite au moins deux classes différentes.")
    if task == "classification" and work[target].value_counts().min() < 2:
        raise ValueError("Chaque classe doit contenir au moins deux exemples.")
    if group_column is not None:
        if work[group_column].isna().any():
            raise ValueError("Les identifiants de groupe doivent être présents sur toutes les lignes.")
        if work[group_column].nunique() < 2:
            raise ValueError("Il faut au moins deux groupes distincts.")
    # Les valeurs manquantes peuvent être imputées ; les colonnes totalement vides non.
    X = as_model_input(work, features)
    if X.isna().all().any():
        bad = X.columns[X.isna().all()].tolist()
        raise ValueError("Caractéristiques complètement vides : " + ", ".join(bad))
    return work, X, group_column, count_before - len(work)


def train_supervised(
    table: pd.DataFrame,
    task: str,
    target: str,
    features: list[str],
    model_name: str,
    group_column: str | None = None,
    degree: int = 2,
    *,
    use_gtzan_split: bool = False,
    preparation: dict | None = None,
    hyperparameters: dict | None = None,
    cv_folds: int = 0,
) -> dict:
    """Retourne un dict avec pipeline, metrics, predictions, metadata.

    preparation: {"imputation": median|mean|most_frequent,
        "scaling": auto|standard|minmax|robust|none}; ajusté sur le train uniquement.
    hyperparameters: réglages du modèle (voir models.catalog.HYPERPARAMETERS).
    cv_folds: si >= 2, validation croisée (groupée si group_column) sur le train.

    task: 'classification' ou 'regression'.
    model_name (classification): logistic_regression, decision_tree, gaussian_nb,
        svm, knn, neural_network, random_forest.
    model_name (regression): linear_simple, linear_multiple, polynomial.
    degree: degré de la régression polynomiale (2 par défaut).
    """
    work, X, group_column, dropped_targets = _validated_data(
        table, task, target, features, group_column, model_name, degree
    )
    preparation = normalise_preparation(preparation)
    canonical = CLASSIFIER_ALIASES.get(model_name, model_name)
    params = coerce_hyperparameters(canonical, hyperparameters) if task == "classification" else {}
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 0 or cv_folds == 1 or cv_folds > 20:
        raise ValueError("cv_folds doit valoir 0 (désactivé) ou un entier de 2 à 20.")
    y = work[target]
    excluded_rows = 0
    if use_gtzan_split:
        if task != "classification" or target != "genre" or group_column != "recording_id":
            raise ValueError("The GTZAN split requires genre classification grouped by recording_id.")
        partitions = np.array(recording_split(work[group_column], y))
        train_idx = np.flatnonzero(partitions == "train")
        test_idx = np.flatnonzero(partitions == "test")
        excluded_rows = int(np.count_nonzero(partitions == "excluded"))
    elif group_column is not None:
        attempts = 32 if task == "classification" else 1
        splitter = GroupShuffleSplit(n_splits=attempts, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        classes = set(y.unique())
        for train_idx, test_idx in splitter.split(X, y, groups=work[group_column]):
            if task == "regression" or (
                set(y.iloc[train_idx]) == classes and set(y.iloc[test_idx]) == classes
            ):
                break
    else:
        indices = np.arange(len(work))
        stratify = y if task == "classification" else None
        try:
            train_idx, test_idx = train_test_split(
                indices, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
            )
        except ValueError as exc:
            raise ValueError(f"Découpage impossible avec ces classes : {exc}") from exc

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    if len(X_test) < 2:
        raise ValueError("Le jeu de test contient moins de deux lignes : ajoutez des données.")
    if X_train.isna().all().any():
        raise ValueError("Au moins une caractéristique est entièrement manquante dans le train.")
    if task == "classification":
        expected_classes = set(y.unique())
        if set(y_train.unique()) != expected_classes or set(y_test.unique()) != expected_classes:
            raise ValueError(
                "La séparation train/test ne contient pas toutes les classes des deux côtés. "
                "Ajoutez des exemples/groupes ou adaptez le découpage sans mélanger les enregistrements."
            )
        if model_name == "knn" and len(X_train) < 5:
            raise ValueError("KNN nécessite au moins cinq exemples d'entraînement.")

    def make_pipeline():
        preprocessing = build_preprocessing(
            work, features, canonical, preparation, degree if model_name == "polynomial" else None
        )
        if task == "classification":
            estimator = CLASSIFIERS[canonical]()
            if params:
                estimator.set_params(**params)
        else:
            estimator = LinearRegression()
        return Pipeline([("preprocessing", preprocessing), ("model", estimator)])

    run_warnings: list[str] = []
    pipeline = make_pipeline()
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X_train, y_train)
    fit_seconds = perf_counter() - started
    run_warnings += _summarise_warnings(caught)
    predicted = pipeline.predict(X_test)
    if task == "classification":
        baseline = DummyClassifier(strategy="most_frequent")
    else:
        baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)

    if task == "classification":
        metrics = {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "f1_macro": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
            "precision_macro": float(precision_score(y_test, predicted, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, predicted, average="macro", zero_division=0)),
            "baseline_accuracy": float(accuracy_score(y_test, baseline_pred)),
            "baseline_f1_macro": float(f1_score(y_test, baseline_pred, average="macro", zero_division=0)),
        }
    else:
        metrics = {
            "mae": float(mean_absolute_error(y_test, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
            "r2": float(r2_score(y_test, predicted)),
            "baseline_mae": float(mean_absolute_error(y_test, baseline_pred)),
            "baseline_r2": float(r2_score(y_test, baseline_pred)),
        }
    cv_scores = None
    if cv_folds:
        cv_scores, cv_warnings = _cross_validate(
            make_pipeline, X_train, y_train, task, cv_folds,
            work.iloc[train_idx][group_column] if group_column else None,
        )
        run_warnings += [w for w in cv_warnings if w not in run_warnings]
        for name, scores in (cv_scores or {}).items():
            metrics[f"cv_{name}_mean"] = float(np.mean(scores))
            metrics[f"cv_{name}_std"] = float(np.std(scores))
    preds = pd.DataFrame({
        "row_id": work.iloc[test_idx]["__row_id__"].to_numpy(),
        "actual": y_test.to_numpy(),
        "predicted": predicted,
    })
    metadata = {
        "task": task,
        "target": target,
        "model_name": model_name,
        "settings": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "group_column": group_column,
            "polynomial_degree": degree if model_name == "polynomial" else None,
        },
        "features": list(features),
        "group_column": group_column,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "training_rows": len(train_idx),
        "test_rows": len(test_idx),
        "dropped_missing_targets": dropped_targets,
        "excluded_conflicting_rows": excluded_rows,
        "shared_gtzan_split": use_gtzan_split,
        "polynomial_degree": degree if model_name == "polynomial" else None,
        "feature_version": FEATURE_VERSION if target == "genre" and tuple(features) == AUDIO_FEATURES else None,
        "preparation": preparation,
        "hyperparameters": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
        "estimator": type(pipeline.named_steps["model"]).__name__,
        "fit_seconds": round(fit_seconds, 3),
        "cv_folds": cv_folds or None,
        "cv_scores": cv_scores,
        "warnings": run_warnings,
        "feature_importance": _feature_importance(pipeline, features),
        "fit_curve": _fit_curve(pipeline, work, features, test_idx) if model_name in (
            "linear_simple", "simple_linear", "polynomial") else None,
    }
    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "predictions": preds,
        "metadata": metadata,
    }


def compare_models(
    table: pd.DataFrame,
    task: str,
    target: str,
    features: list[str],
    model_names: list[str],
    group_column: str | None = None,
    degree: int = 2,
    *,
    use_gtzan_split: bool = False,
    preparation: dict | None = None,
    cv_folds: int = 0,
) -> pd.DataFrame:
    """Compare plusieurs modèles sur un découpage reproductible identique.

    Utiliser des lignes et colonnes identiques pour chaque modèle ; ne pas optimiser
    les hyperparamètres à partir des résultats du test.
    """
    rows = []
    for name in model_names:
        result = train_supervised(
            table, task, target, features, name, group_column, degree,
            use_gtzan_split=use_gtzan_split, preparation=preparation, cv_folds=cv_folds,
        )
        rows.append({"model_name": name, **result["metrics"],
                     "warnings": " | ".join(result["metadata"]["warnings"])})
    return pd.DataFrame(rows)


CONVERGENCE_MESSAGE = ("The optimiser stopped before converging; consider more iterations "
                       "or stronger regularisation.")


def _summarise_warnings(caught) -> list[str]:
    if any(issubclass(item.category, ConvergenceWarning) for item in caught):
        return [CONVERGENCE_MESSAGE]
    return []


def _cross_validate(make_pipeline, X, y, task, folds, groups):
    """K-fold validation on the training rows only, keeping groups together."""
    if task == "classification":
        if groups is not None:
            splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=RANDOM_STATE)
        else:
            splitter = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro"}
    else:
        splitter = GroupKFold(folds) if groups is not None else KFold(folds, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"r2": "r2", "mae": "neg_mean_absolute_error"}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            warnings.filterwarnings("ignore", message=".*least populated class.*")
            scores = cross_validate(make_pipeline(), X, y, cv=splitter, scoring=scoring,
                                    groups=None if groups is None else groups.to_numpy(), error_score="raise")
    except ValueError as exc:
        return None, [f"Cross-validation skipped: {exc}"]
    result = {name: [float(-v) if name == "mae" else float(v) for v in scores[f"test_{name}"]]
              for name in scoring}
    return result, _summarise_warnings(caught)


def _feature_importance(pipeline, features):
    """Importance from trees, or mean absolute coefficients from linear models."""
    model = pipeline.named_steps["model"]
    names = prepared_feature_names(pipeline.named_steps["preprocessing"], features)
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        kind = "impurity_importance"
    elif getattr(model, "kernel", "linear") == "linear" and hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        values = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef)
        kind = "mean_abs_coefficient"
    else:
        return None
    if len(values) != len(names):
        return None
    order = np.argsort(values)[::-1]
    return {"kind": kind, "features": [names[i] for i in order], "values": [float(values[i]) for i in order]}


def _fit_curve(pipeline, work, features, test_idx):
    """Points of the fitted line or curve for one-predictor regressions."""
    feature = features[0]
    column = pd.to_numeric(work[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if column.empty:
        return None
    grid = np.linspace(column.min(), column.max(), 120)
    curve = pipeline.predict(pd.DataFrame({feature: grid}))
    return {"feature": feature, "x": grid.tolist(), "y": [float(v) for v in curve],
            "test_x": [None if pd.isna(v) else float(v) for v in work.iloc[test_idx][feature]]}

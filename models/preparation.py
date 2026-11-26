"""User-selectable data preparation, always fitted on the training rows only.

The default options ("median" imputation, "auto" scaling, numeric predictors) build
exactly the same pipeline the team validated, so earlier scores stay reproducible.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, PolynomialFeatures,
                                   RobustScaler, StandardScaler)

IMPUTATION = ("median", "mean", "most_frequent")
SCALING = ("auto", "standard", "minmax", "robust", "none")
TREE_MODELS = {"decision_tree", "random_forest"}
MAX_CATEGORIES = 30
DEFAULT_PREPARATION = {"imputation": "median", "scaling": "auto"}


def normalise_preparation(preparation: dict | None) -> dict:
    """Validate the options and fill in defaults."""
    options = {**DEFAULT_PREPARATION, **(preparation or {})}
    if options["imputation"] not in IMPUTATION:
        raise ValueError(f"Unknown imputation strategy: {options['imputation']}.")
    if options["scaling"] not in SCALING:
        raise ValueError(f"Unknown scaling method: {options['scaling']}.")
    return {"imputation": options["imputation"], "scaling": options["scaling"]}


def split_feature_types(table: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) predictors, preserving the selected order."""
    numeric = [f for f in features if pd.api.types.is_numeric_dtype(table[f])
               and not pd.api.types.is_bool_dtype(table[f])]
    categorical = [f for f in features if f not in numeric]
    return numeric, categorical


def _scaler(scaling: str, model_name: str):
    if scaling == "auto":
        # Trees split on thresholds, so scaling changes nothing for them.
        return None if model_name in TREE_MODELS else StandardScaler()
    return {"standard": StandardScaler, "minmax": MinMaxScaler,
            "robust": RobustScaler, "none": lambda: None}[scaling]()


def build_preprocessing(table: pd.DataFrame, features: list[str], model_name: str,
                        preparation: dict | None = None, degree: int | None = None) -> Pipeline:
    """Build the unfitted preprocessing step for the selected predictors."""
    options = normalise_preparation(preparation)
    numeric, categorical = split_feature_types(table, features)
    scaler = _scaler(options["scaling"], model_name)

    numeric_steps = [("imputer", SimpleImputer(strategy=options["imputation"]))]
    if degree is not None:
        numeric_steps.append(("polynomial", PolynomialFeatures(degree=degree, include_bias=False)))
    if scaler is not None:
        numeric_steps.append(("scaler", scaler))
    numeric_pipeline = Pipeline(numeric_steps)
    if not categorical:
        return numeric_pipeline

    for column in categorical:
        if table[column].nunique(dropna=True) > MAX_CATEGORIES:
            raise ValueError(f"{column} has more than {MAX_CATEGORIES} categories; "
                             "it looks like an identifier or free text.")
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [("categorical", categorical_pipeline, categorical)]
    if numeric:
        transformers.insert(0, ("numeric", numeric_pipeline, numeric))
    return Pipeline([("columns", ColumnTransformer(transformers, verbose_feature_names_out=False))])


def prepared_feature_names(preprocessing, features: list[str]) -> list[str]:
    """Names of the columns the model actually receives (after one-hot/polynomial)."""
    try:
        return [str(name) for name in preprocessing.get_feature_names_out(features)]
    except (AttributeError, ValueError, TypeError):
        return list(features)


def as_model_input(table: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Copy the predictors, mapping infinities to missing and text to object dtype."""
    X = table[features].copy()
    numeric, categorical = split_feature_types(table, features)
    if numeric:
        X[numeric] = X[numeric].replace([float("inf"), float("-inf")], float("nan"))
    for column in categorical:
        X[column] = X[column].map(lambda value: value if pd.isna(value) else str(value)).astype(object)
    return X

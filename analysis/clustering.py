import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.pipeline import Pipeline

from models.preparation import as_model_input, build_preprocessing, normalise_preparation

RANDOM_STATE = 42


def _validate(table, features, k):
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("Fournir un tableau pandas non vide.")

    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError("Choisir au moins une caractéristique numérique.")

    if len(features) != len(set(features)):
        raise ValueError("Les caractéristiques doivent être uniques.")

    if set(features) & {"clip_id", "recording_id", "genre"}:
        raise ValueError("Les identifiants et le genre sont exclus du clustering.")

    absent = [col for col in features if col not in table.columns]
    if absent:
        raise ValueError(f"Colonnes absentes : {absent}")

    if isinstance(k, bool) or not isinstance(k, int) or not (2 <= k < len(table)):
        raise ValueError("k doit être compris entre 2 et le nombre de lignes moins 1.")

    X = as_model_input(table, list(features))
    if X.isna().all().any():
        raise ValueError("Une caractéristique est entièrement manquante.")
    return X


def _pipeline(table, features, k, preparation):
    # Préparation (imputation, normalisation, encodage) et K-means dans un même pipeline
    return Pipeline([
        ("preprocessing", build_preprocessing(table, list(features), "kmeans", preparation)),
        ("kmeans", KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)),
    ])


def run_clustering(table, features, k, *, preparation=None, label_column=None):
    """Regrouper les morceaux selon leurs caractéristiques.

    preparation : options d'imputation et de normalisation (models.preparation).
    label_column : étiquette connue, jamais utilisée pour former les groupes,
        seulement pour mesurer l'accord groupes/étiquettes (ARI, NMI).
    """
    X = _validate(table, features, k)
    preparation = normalise_preparation(preparation)
    pipeline = _pipeline(table, features, k, preparation)
    labels = pipeline.fit_predict(X)

    # Évaluation du clustering
    n_clusters = len(np.unique(labels))
    X_scaled = pipeline[:-1].transform(X)

    silhouette = (
        float(silhouette_score(X_scaled, labels))
        if 2 <= n_clusters < len(table)
        else None
    )
    metrics = {
        "silhouette_score": silhouette,
        "n_clusters_found": n_clusters,
        "inertia": float(pipeline.named_steps["kmeans"].inertia_),
    }
    if label_column is not None:
        if label_column in features:
            raise ValueError("L'étiquette de comparaison ne peut pas être une caractéristique.")
        known = table[label_column]
        mask = known.notna().to_numpy()
        if mask.sum() >= 2:
            metrics["adjusted_rand_index"] = float(adjusted_rand_score(known[mask].astype(str), labels[mask]))
            metrics["normalized_mutual_info"] = float(
                normalized_mutual_info_score(known[mask].astype(str), labels[mask]))

    # Association de chaque morceau à son cluster
    row_ids = (
        table["clip_id"].to_numpy()
        if "clip_id" in table
        else table.index.to_numpy()
    )

    predictions = pd.DataFrame({
        "row_id": row_ids,
        "cluster": labels,
    })

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "predictions": predictions,
        "metadata": {
            "task": "clustering",
            "model_name": "kmeans",
            "features": list(features),
            "settings": {"k": k, "random_state": RANDOM_STATE},
            "k": k,
            "random_state": RANDOM_STATE,
            "preparation": preparation,
            "label_column": label_column,
        },
    }


def scan_k(table, features, k_values=range(2, 11), *, preparation=None):
    """Inertie (méthode du coude) et silhouette pour plusieurs valeurs de k."""
    X = _validate(table, features, 2)
    preparation = normalise_preparation(preparation)
    rows = []
    for k in k_values:
        if not 2 <= k < len(table):
            continue
        pipeline = _pipeline(table, features, k, preparation)
        labels = pipeline.fit_predict(X)
        X_scaled = pipeline[:-1].transform(X)
        silhouette = float(silhouette_score(X_scaled, labels)) if len(np.unique(labels)) > 1 else None
        rows.append({"k": k, "inertia": float(pipeline.named_steps["kmeans"].inertia_),
                     "silhouette_score": silhouette})
    return pd.DataFrame(rows)

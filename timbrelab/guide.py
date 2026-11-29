"""In-app tutorial: the workflow, every algorithm, and how to read the scores."""

import streamlit as st

from models.catalog import ALGORITHMS
from timbrelab.contracts import MODELS
from timbrelab.studio import section_heading

STEPS = {
    "en": [
        ("Import", "Pick a built-in dataset (real GTZAN music features, scikit-learn classics), upload a CSV, "
                   "download one from a link or OpenML, or type a small table yourself."),
        ("Explore", "Check rows, column types and missing values, look at distributions, correlations and "
                    "scatter plots, then clean the table: remove duplicates, drop columns or rows with gaps."),
        ("Configure", "Choose a task (classification, regression, clustering), the target, the predictors and a "
                      "model. Tune its settings, the missing-value strategy and the normalisation, and optionally "
                      "enable k-fold cross-validation. Run one model, or compare them all on the same split."),
        ("Results", "Read the scores, the confusion matrix or fitted curve, per-class scores, the most frequent "
                    "mistakes and feature importance. Upload a WAV to predict its genre with the trained model."),
        ("Export", "Download one ZIP with predictions, scores, charts, session details and the fitted model."),
    ],
    "fr": [
        ("Importer", "Choisissez un jeu intégré (caractéristiques musicales GTZAN réelles, classiques de "
                     "scikit-learn), importez un CSV, téléchargez-en un depuis un lien ou OpenML, ou saisissez "
                     "un petit tableau vous-même."),
        ("Explorer", "Vérifiez les lignes, les types et les valeurs manquantes, observez distributions, "
                     "corrélations et nuages de points, puis nettoyez : doublons, colonnes ou lignes incomplètes."),
        ("Configurer", "Choisissez une tâche (classification, régression, regroupement), la cible, les variables "
                       "et un modèle. Réglez ses paramètres, la gestion des valeurs manquantes et la "
                       "normalisation, et activez si besoin la validation croisée. Lancez un modèle ou comparez-"
                       "les tous sur le même découpage."),
        ("Résultats", "Lisez les scores, la matrice de confusion ou la courbe ajustée, les scores par classe, les "
                      "erreurs fréquentes et l’importance des variables. Importez un WAV pour prédire son genre."),
        ("Exporter", "Téléchargez un ZIP avec prédictions, scores, graphiques, détails et modèle entraîné."),
    ],
}

PRACTICES = {
    "en": [
        "Preprocessing (imputation, scaling, encoding) is fitted on the training rows only, then applied to the "
        "test rows, so no information from the test set leaks into the model.",
        "Excerpts of the same recording are kept on the same side of the split (grouped split on recording_id). "
        "Otherwise the model is tested on music it has effectively already heard.",
        "Compare every model with its baseline: a classifier that always predicts the most frequent class, or a "
        "regressor that always predicts the average.",
        "Use cross-validation (on the training rows) to choose a model or a setting; look at the test score once, "
        "at the end. Tuning on the test score makes it optimistic.",
        "Text columns with at most 30 distinct values are one-hot encoded automatically; identifiers are excluded.",
    ],
    "fr": [
        "Le prétraitement (imputation, normalisation, encodage) est ajusté uniquement sur les lignes "
        "d’entraînement puis appliqué au test : aucune information du test ne fuit dans le modèle.",
        "Les extraits d’un même enregistrement restent du même côté du découpage (regroupement par "
        "recording_id). Sinon, le modèle serait testé sur une musique qu’il a déjà entendue.",
        "Comparez chaque modèle à sa référence : la classe la plus fréquente en classification, la moyenne en "
        "régression.",
        "Utilisez la validation croisée (sur l’entraînement) pour choisir un modèle ou un réglage ; ne regardez le "
        "score de test qu’une fois, à la fin. Régler sur le test rend le score trop optimiste.",
        "Les colonnes texte ayant au plus 30 valeurs distinctes sont encodées en one-hot automatiquement ; les "
        "identifiants sont exclus.",
    ],
}

METRICS = {
    "en": [
        ("Accuracy", "share of correct predictions."),
        ("Precision / recall / F1 (macro)", "per-class quality averaged so that small classes count as much as "
                                            "large ones."),
        ("MAE / RMSE", "average error in the target's units; RMSE penalises large errors more."),
        ("R²", "1 is perfect, 0 is no better than predicting the average, negative is worse."),
        ("Silhouette", "from −1 to 1; higher means tighter, better separated clusters."),
        ("Adjusted Rand index", "agreement between clusters and known labels; 0 is chance, 1 is identical."),
    ],
    "fr": [
        ("Exactitude", "proportion de prédictions correctes."),
        ("Précision / rappel / F1 (macro)", "qualité par classe, moyennée pour que les petites classes comptent "
                                            "autant que les grandes."),
        ("MAE / RMSE", "erreur moyenne dans l’unité de la cible ; la RMSE pénalise davantage les grosses erreurs."),
        ("R²", "1 est parfait, 0 ne fait pas mieux que la moyenne, une valeur négative fait pire."),
        ("Silhouette", "de −1 à 1 ; plus elle est élevée, plus les groupes sont compacts et séparés."),
        ("Indice de Rand ajusté", "accord entre groupes et étiquettes connues ; 0 = hasard, 1 = identiques."),
    ],
}

TITLES = {
    "en": ("Tutorial", "How the studio works", "How each algorithm works", "Good practice built in",
           "Reading the scores", "Classification", "Regression", "Clustering"),
    "fr": ("Tutoriel", "Fonctionnement du studio", "Fonctionnement de chaque algorithme",
           "Bonnes pratiques intégrées", "Lire les scores", "Classification", "Régression", "Regroupement"),
}


def show_guide():
    language = st.session_state.get("language", "en")
    titles = TITLES[language]
    section_heading("06 / GUIDE", titles[0])
    st.subheader(titles[1])
    for number, (step, text) in enumerate(STEPS[language], start=1):
        st.markdown(f"**{number}. {step}** — {text}")
    st.subheader(titles[2])
    for task, heading in zip(("classification", "regression", "clustering"), titles[5:]):
        st.markdown(f"**{heading}**")
        for label, name in MODELS[task].items():
            title, english, french = ALGORITHMS[name]
            with st.expander(title if language == "en" else label_fr(title)):
                st.markdown(french if language == "fr" else english)
    st.subheader(titles[3])
    for line in PRACTICES[language]:
        st.markdown(f"- {line}")
    st.subheader(titles[4])
    for name, meaning in METRICS[language]:
        st.markdown(f"- **{name}** — {meaning}")


def label_fr(title):
    from timbrelab.i18n import FR
    return FR.get(title, title)

"""Session-local interface translations; data and model identifiers stay stable."""
import streamlit as st
from functools import partial

FR = {
    "Take your discoveries with you.": "Emportez vos découvertes.",
    "Save the story of your session, ready for your next idea.": "Enregistrez votre session pour vos prochaines idées.",
    "Prepare labelled folders with python -m audio.batch. See the linked instructions for dataset preparation and duplicate grouping.": "Préparez les dossiers étiquetés avec python -m audio.batch. Consultez les instructions pour la préparation et le regroupement des doublons.",
    "Single WAV: open **Results → Listen, measure, predict**. For labelled preparation, see [Charaf's extraction instructions](https://github.com/Charaf9999/TimbreLab/blob/fb5350dc15c15eb48c38c8bf197a60e328802c77/docs/audio-dataset.md).": "Pour un WAV, ouvrez **Résultats → Écouter, mesurer, prédire**. Pour préparer un corpus étiqueté, consultez [les instructions de Charaf](https://github.com/Charaf9999/TimbreLab/blob/fb5350dc15c15eb48c38c8bf197a60e328802c77/docs/audio-dataset.md).",
    "This GTZAN dataset requires recording_id grouping, including regression.": "Ce corpus GTZAN exige un regroupement par recording_id, y compris en régression.",
    "Select recording_id to keep excerpts of each recording together.": "Sélectionnez recording_id pour conserver ensemble les extraits de chaque enregistrement.",
    "Choose at least one numeric predictor.": "Choisissez au moins une variable explicative numérique.",
    "Choose a target column.": "Choisissez une colonne cible.",
    "Choose a numeric target for regression.": "Choisissez une cible numérique pour la régression.",
    "Simple and polynomial regression require exactly one predictor.": "Les régressions simple et polynomiale exigent une seule variable explicative.",
    "Multiple linear regression requires at least two predictors.": "La régression multiple exige au moins deux variables explicatives.",
    "Classification requires at least two target classes.": "La classification exige au moins deux classes.",
    "Each class needs at least two labelled rows before a train/test split is possible.": "Chaque classe doit contenir au moins deux lignes étiquetées avant la séparation entraînement/test.",
    "Each labelled row needs a recording/group ID for a grouped split.": "Chaque ligne étiquetée doit avoir un identifiant d’enregistrement ou de groupe.",
    "A grouped split needs at least two distinct original recordings/groups.": "La séparation par groupes exige au moins deux enregistrements ou groupes distincts.",
    "Choose at least two clusters and fewer clusters than data rows.": "Choisissez au moins deux groupes, avec un nombre inférieur au nombre de lignes.",
    "Predictors contain missing values. The fitted pipeline must handle them.": "Les variables contiennent des valeurs manquantes. Le pipeline doit les traiter.",
    "There are no numeric target columns after excluding IDs.": "Aucune cible numérique disponible après exclusion des identifiants.",
    "There are no target columns after excluding IDs.": "Aucune cible disponible après exclusion des identifiants.",
    "Example dataset": "Données d’exemple", "Imported": "Importé",
    "{source} · {filename} · {rows} rows · {columns} columns": "{source} · {filename} · {rows} lignes · {columns} colonnes",
    "Showing the first {shown} of {total} rows. Downloads include the full table.": "Affichage de {shown} lignes sur {total}. Les téléchargements contiennent toute la table.",
    "audio_v1 · 16 ordered predictors. A missing tempo is handled by the fitted pipeline.": "audio_v1 · 16 variables ordonnées. Le pipeline traite les valeurs de tempo manquantes.",
    "Save what you discovered.": "Enregistrez vos découvertes.",
    "Keep the data, the visuals, and the model behind your session.": "Conservez les données, les graphiques et le modèle de votre session.",
    "Run an analysis or preview the sample session to unlock a result pack.": "Lancez une analyse ou ouvrez l’exemple pour télécharger une session.",
    "The analysis could not complete. Check the dataset and model settings, then try again.": "L’analyse a échoué. Vérifiez les données et les paramètres du modèle, puis réessayez.",
    "Audio dependencies are missing. Install requirements.txt and restart the app.": "Des dépendances audio manquent. Installez requirements.txt et relancez l’application.",
    "This WAV could not be analysed. Try another readable WAV file.": "Ce WAV n’a pas pu être analysé. Essayez un autre fichier lisible.",
    "The fitted model could not predict this WAV. Check its preprocessing and feature metadata.": "La prédiction a échoué. Vérifiez le prétraitement et les caractéristiques attendues par le modèle.",
    "This fitted model could not be saved. You can still download the results and scores.": "Le modèle n’a pas pu être enregistré. Les résultats et scores restent téléchargeables.",
    "Music excerpts should be split by their original recording. Select recording_id for audio evaluation.": "Les extraits doivent être séparés par enregistrement d’origine. Sélectionnez recording_id pour l’évaluation audio.",
    "GTZAN preparation audit": "Audit de préparation GTZAN",
    "Predicted genre: {genre}": "Genre prédit : {genre}",
    "{task} session complete · {model}": "Analyse {task} terminée · {model}",
    "{count} rows · The CSV contains the full result.": "{count} lignes · Le CSV contient tous les résultats.",
    "Recognised IDs are always excluded: ": "Les identifiants reconnus sont toujours exclus : ",
    "Get {format}": "Télécharger {format}",
    "Row ID": "Identifiant", "Actual": "Réel", "Predicted": "Prédit",
    "Import": "Importer", "Explore": "Explorer", "Configure": "Configurer",
    "Results": "Résultats", "Export": "Exporter",
    "Classification": "Classification", "Regression": "Régression", "Clustering": "Regroupement",
    "Music genres": "Genres musicaux", "Import a CSV": "Importer un CSV",
    "Explore dataset": "Explorer les données", "CSV from your computer": "CSV depuis votre ordinateur",
    "Up to 20 MB. Include column names in the first row.": "20 Mo maximum. Indiquez les noms des colonnes sur la première ligne.",
    "Choose a CSV file": "Choisir un fichier CSV", "Data source": "Source des données",
    "Music genres is a synthetic example of music feature data.": "Genres musicaux est un exemple synthétique de caractéristiques audio.",
    "Preview sample results": "Voir un exemple de résultats",
    "Choose a CSV to import, or select a built-in example.": "Importez un CSV ou sélectionnez l’exemple intégré.",
    "Download current table · CSV": "Télécharger la table · CSV", "Configure analysis": "Configurer l’analyse",
    "Choose a music analysis task, then select the audio features to use.": "Choisissez une analyse, puis les caractéristiques audio à utiliser.",
    "Task": "Type d’analyse", "Identifier columns to exclude": "Colonnes d’identifiants à exclure",
    "Model": "Modèle", "Numeric predictors": "Variables explicatives numériques", "Run analysis": "Lancer l’analyse",
    "CSV import options": "Options d’import CSV", "Separator": "Séparateur", "Encoding": "Encodage",
    "Auto": "Automatique", "Comma": "Virgule", "Semicolon": "Point-virgule", "Tab": "Tabulation",
    "Prepare features from WAV recordings": "Préparer les caractéristiques à partir de WAV",
    "Import a dataset first to see its rows and charts.": "Importez des données pour afficher les lignes et graphiques.",
    "Import a dataset first to choose an analysis.": "Importez des données pour choisir une analyse.",
    "Rows": "Lignes", "Columns": "Colonnes", "Missing cells": "Valeurs manquantes", "Duplicate rows": "Lignes en double",
    "Clips per genre": "Extraits par genre", "Column health": "État des colonnes",
    "Explore a column": "Explorer une colonne", "Download this chart · PNG": "Télécharger ce graphique · PNG",
    "Showing the 15 most frequent values.": "Les 15 valeurs les plus fréquentes sont affichées.",
    "Numeric summary": "Résumé numérique", "Missing values are included in the counts above.": "Les valeurs manquantes sont comptabilisées ci-dessus.",
    "This table has no numeric columns. Import numeric predictors to configure an analysis.": "Cette table ne contient aucune colonne numérique. Importez des variables numériques pour configurer une analyse.",
    "Target column": "Colonne cible", "Known label to exclude (optional)": "Étiquette connue à exclure (facultatif)",
    "(No label)": "(Aucune étiquette)", "(None)": "(Aucun)", "Number of clusters": "Nombre de groupes",
    "Keep rows from the same recording/group together": "Conserver ensemble les lignes du même enregistrement ou groupe",
    "Excluded columns and reasons": "Colonnes exclues et raisons", "Running analysis…": "Analyse en cours…",
    "Close sample preview": "Fermer l’exemple", "Logistic regression": "Régression logistique",
    "Decision tree": "Arbre de décision", "Gaussian Naive Bayes": "Naïf bayésien gaussien",
    "Support vector machine": "Machine à vecteurs de support", "K-nearest neighbours": "K plus proches voisins",
    "Random Forest": "Forêt aléatoire", "Neural network (MLP)": "Réseau de neurones (MLP)",
    "Simple linear regression": "Régression linéaire simple", "Multiple linear regression": "Régression linéaire multiple",
    "Polynomial regression": "Régression polynomiale", "Model and run details": "Détails du modèle et de l’analyse",
    "Cluster assignments": "Affectations aux groupes", "Row-by-row predictions": "Prédictions par ligne",
    "Download predictions · CSV": "Télécharger les prédictions · CSV", "Open Export": "Ouvrir les exports",
    "Accuracy": "Exactitude", "F1 macro": "F1 macro", "Baseline accuracy": "Exactitude de référence",
    "Baseline f1 macro": "F1 macro de référence", "Mean absolute error": "Erreur absolue moyenne",
    "Silhouette score": "Score de silhouette", "Listen, measure, predict": "Écouter, mesurer, prédire",
    "Choose a WAV file": "Choisir un fichier WAV", "Extract WAV features": "Extraire les caractéristiques WAV",
    "Measuring the audio… The first run can take longer.": "Analyse du son… Le premier calcul peut prendre plus de temps.",
    "Download WAV features · CSV": "Télécharger les caractéristiques WAV · CSV", "Predict WAV genre": "Prédire le genre du WAV",
    "Download WAV prediction · CSV": "Télécharger la prédiction WAV · CSV",
    "Sample session pack": "Pack de session d’exemple", "Complete session pack": "Pack de session complet",
    "Download session pack · ZIP": "Télécharger la session · ZIP", "Download individual files": "Télécharger les fichiers séparément",
    "Predictions": "Prédictions", "Scores": "Scores", "Chart": "Graphique", "Session details": "Détails de la session",
    "Fitted model": "Modèle entraîné", "Current analysis setup": "Configuration actuelle",
    "Download analysis configuration · JSON": "Télécharger la configuration · JSON",
    "Your next discovery starts here.": "Votre prochaine découverte commence ici.",
    "Bring your music feature table, or take the studio for a spin with our example.": "Importez votre table de caractéristiques musicales ou essayez notre exemple.",
    "Look a little closer.": "Explorez vos données.", "Every feature has a story. Explore the shape of your music.": "Découvrez les caractéristiques de votre musique.",
    "Shape your experiment.": "Configurez votre expérience.", "Let the data speak.": "Laissez parler les données.",
    "The scores, the patterns, and the details behind your session.": "Les scores, les tendances et les détails de votre session.",
    "Your session, ready to go.": "Votre session prête à emporter.",
    "Predict a music genre from numeric audio features.": "Prédire le genre musical à partir de caractéristiques audio numériques.",
    "Predict a numeric audio measurement, such as tempo in beats per minute (BPM).": "Prédire une mesure audio numérique, comme le tempo en battements par minute (BPM).",
    "Find groups of clips with similar audio features, without using genre labels.": "Regrouper les extraits selon leurs caractéristiques audio, sans utiliser les genres.",
    "This column will not be used to form clusters.": "Cette colonne sera exclue du calcul des groupes.",
    "Keep IDs out of the model. Add any identifier whose name does not end in _id.": "Excluez les identifiants. Ajoutez ceux dont le nom ne se termine pas par _id.",
    "The selected target is excluded from predictors. Genre labels and IDs are also excluded.": "La cible sélectionnée, les genres et les identifiants sont exclus des variables explicatives.",
    "Sample session · These example predictions are illustrative and separate from your imported data.": "Session d’exemple · Ces prédictions illustratives sont indépendantes des données importées.",
    "Your results will appear here after you run a session in Configure. You can open a sample session from Import.": "Vos résultats apparaîtront ici après avoir lancé l’analyse dans Configurer. Un exemple est disponible dans Importer.",
    "Train a genre classifier in Configure to enable WAV prediction.": "Entraînez un classifieur de genre dans Configurer pour activer la prédiction WAV.",
    "Train on real audio features before predicting a WAV genre.": "Entraînez le modèle sur de vraies caractéristiques audio avant de prédire le genre d’un WAV.",
    "Upload one WAV: mono at 22,050 Hz, up to the first 30 seconds, at least 1 second. The same extractor prepares training features and your new clip.": "Importez un WAV d’au moins une seconde. L’analyse utilise jusqu’à 30 secondes en mono à 22 050 Hz, avec le même extracteur que pour l’entraînement.",
    "One ZIP with a Start Here guide, predictions, scores, session details and any available chart or fitted model.": "Un ZIP contenant le guide, les prédictions, les scores, les détails de session et le graphique ou modèle disponible.",
    "Open the rows in Excel or another spreadsheet.": "Ouvrez les lignes dans Excel ou un autre tableur.",
    "Keep the evaluation numbers for your report.": "Conservez les scores pour votre rapport.",
    "Insert the visualization into slides or a report.": "Insérez le graphique dans une présentation ou un rapport.",
    "Keep a record of what ran.": "Conservez les paramètres de l’analyse.",
    "Reuse the trained pipeline in Python.": "Réutilisez le pipeline entraîné en Python.",
    "Save your current choices, including the target and predictors, before running an analysis.": "Enregistrez vos choix, dont la cible et les variables, avant de lancer l’analyse.",
    "Read across an actual label to see what the model predicted. The diagonal shows correct predictions.": "Chaque ligne indique les prédictions pour un genre réel. La diagonale montre les prédictions correctes.",
    "Points closer to the gold line are closer to the actual values.": "Les points proches de la ligne dorée correspondent aux prédictions les plus proches des valeurs réelles.",
    "The bars show how many rows landed in each group.": "Les barres indiquent le nombre de lignes dans chaque groupe.",
    "Predicted label": "Étiquette prédite", "Actual label": "Étiquette réelle", "Where the labels matched": "Matrice de confusion",
    "Actual value": "Valeur réelle", "Predicted value": "Valeur prédite", "Actual vs. predicted": "Valeurs réelles et prédites",
    "Rows per cluster": "Lignes par groupe", "Cluster": "Groupe", "No values to display": "Aucune valeur à afficher",
    "Share of predictions that match the actual label.": "Proportion de prédictions correspondant à l’étiquette réelle.",
}


def t(text, language=None):
    """Translate presentation text using this browser session's language."""
    if not isinstance(text, str) or (language or st.session_state.get("language", "en")) != "fr":
        return text
    if text.startswith("**") and text.endswith("**"):
        return "**" + t(text[2:-2], "fr") + "**"
    return FR.get(text, text)


def formatter():
    """Capture the language for widgets that format values after a rerun."""
    return partial(t, language=st.session_state.get("language", "en"))


def toggle_language():
    old = st.session_state.get("language", "en")
    stage = st.session_state.get("studio_stage", "Import")
    reverse = {FR.get(s, s): s for s in ("Import", "Explore", "Configure", "Results", "Export")}
    stage = reverse.get(stage, stage)
    st.session_state["language"] = "fr" if old == "en" else "en"
    st.session_state["studio_stage"] = t(stage)


def translated_html(html):
    """Translate the fixed decorative markup, without touching uploaded data."""
    if st.session_state.get("language", "en") != "fr":
        return html
    replacements = {
        "MUSIC FEATURE STUDIO": "STUDIO D’ANALYSE MUSICALE",
        "MADE FOR CURIOUS EARS": "POUR LES OREILLES CURIEUSES",
        "Welcome to TimbreLab": "Bienvenue dans TimbreLab",
        "Find the patterns<br>in your <em>sound.</em>": "Découvrez les motifs<br>de votre <em>musique.</em>",
        "A space to explore music, uncover its character,": "Un espace pour explorer la musique, découvrir son caractère",
        "and turn audio features into discoveries.": "et transformer ses caractéristiques en découvertes.",
        "Classify genres": "Classer les genres", "Predict tempo": "Prédire le tempo",
        "Discover patterns": "Découvrir les tendances", "A different way to listen.": "Une autre façon d’écouter.",
        "For the art of understanding sound.": "Pour comprendre l’art du son.",
        "YOUR COLLECTION": "VOTRE COLLECTION", "TAKE IT FOR A SPIN": "ESSAYEZ LE STUDIO",
    }
    for english, french in replacements.items():
        html = html.replace(english, french)
    return html

# TimbreLab — Guide d’utilisation et tutoriels

Ce guide accompagne l’application. Il reprend, pour chaque fonctionnalité demandée dans le
cahier des charges du module M112, où la trouver et comment l’utiliser. Le même contenu, plus
court, est disponible dans l’onglet **Guide** de l’application (bouton **Français** en haut).

## 1. Lancer l’application

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrir l’adresse affichée (en général http://localhost:8501).

## 2. Correspondance avec le cahier des charges

| Exigence | Où dans TimbreLab |
| --- | --- |
| Créer, importer ou extraire les données depuis des plateformes | **Importer** : jeux intégrés (GTZAN réel, pourboires, Iris, Vin, Cancer du sein, Diabète), import CSV, **Lien ou plateforme** (lien CSV public ou OpenML), **Créer un tableau** (saisie directe) |
| Représentation graphique des données | **Explorer** : distributions, comptages, matrice de corrélation, nuage de points coloré par catégorie, résumé numérique |
| Gestion des données : nettoyage, valeurs manquantes, normalisation | **Explorer → Nettoyer les données** (doublons, colonnes, lignes incomplètes) ; **Configurer → Préparation des données** (imputation moyenne/médiane/mode, normalisation z-score, min-max, robuste, aucune) ; encodage one-hot automatique des variables texte |
| Algorithmes : régression simple, multiple, polynomiale, logistique, arbre, Bayes naïf, SVM, Random Forest, KNN, K-means, réseaux de neurones | **Configurer → Modèle**, avec réglage des hyperparamètres et explication de chaque algorithme |
| Validation des modèles | Découpage entraînement/test (groupé par enregistrement pour l’audio), validation croisée k-fold, référence naïve, **Comparer tous les modèles** sur le même découpage |
| Visualisation des résultats | **Résultats** : matrice de confusion, scores par classe, erreurs fréquentes, importance des variables, courbe ajustée et résidus, carte PCA et profils des groupes, méthode du coude et silhouette |
| Exportation des résultats, modèles et visualisations | **Exporter** : ZIP avec prédictions, scores, graphiques PNG, détails JSON et modèle entraîné `.joblib` |
| Documentation et tutoriels | Ce guide, l’onglet **Guide**, le README et les docstrings du code |

## 3. Tutoriel 1 — Classer les genres musicaux (GTZAN)

1. **Importer** → *Exemple intégré* → **Genres musicaux GTZAN (999 extraits réels)**.
2. **Explorer** : vérifier 999 lignes, 19 colonnes, 10 genres ; ouvrir l’audit GTZAN.
3. **Configurer** : tâche *Classification*, cible `genre`, les 16 caractéristiques audio,
   regroupement `recording_id` (obligatoire : les extraits d’un même enregistrement ne doivent
   pas être à la fois en entraînement et en test).
4. Choisir **Forêt aléatoire**, *Validation croisée : 5 plis*, puis **Lancer l’analyse**.
5. **Résultats** : exactitude 64,0 % sur 200 extraits de test, F1 macro 0,633 ; la validation
   croisée donne environ 61 % ± 3 %. Lire la matrice de confusion et les erreurs fréquentes.
6. Dans **Écouter, mesurer, prédire**, importer un WAV pour prédire son genre.

**Comparer les modèles.** Le bouton **Comparer tous les modèles** entraîne les 7 classifieurs
sur le même découpage. Avec la validation croisée activée, le classement se fait sur
l’entraînement uniquement : la forêt aléatoire arrive en tête (≈ 61 %), alors que le SVM obtient
le meilleur score sur le test (67 %). Choisir un modèle d’après la validation puis le confirmer
une seule fois sur le test évite un score de test trop optimiste.

## 4. Tutoriel 2 — Régressions simple, multiple et polynomiale

1. **Importer** → **Pourboires au restaurant (régression)** ; la tâche *Régression* et la cible
   `tip` sont proposées.
2. *Régression linéaire simple* avec `bill` : la courbe ajustée est une droite.
3. *Régression polynomiale*, degré 2 à 5 : la courbe peut se plier ; comparer les R² en
   validation croisée pour éviter le surapprentissage.
4. *Régression linéaire multiple* avec `bill` et `party_size`.
5. Lire MAE, RMSE et R², et le graphique des résidus.

## 5. Tutoriel 3 — Regroupement K-means

1. **Importer** → **Fleurs d’iris (scikit-learn)**, tâche *Regroupement*, étiquette `species`
   exclue du calcul.
2. **Trouver un bon k (2–10)** : coude de l’inertie et silhouette.
3. **Lancer l’analyse** avec k = 3 : silhouette, indice de Rand ajusté (accord avec les
   espèces), carte PCA et profils des groupes, tableau groupes × espèces.

## 6. Tutoriel 4 — Données venant d’une plateforme ou saisies à la main

* **Lien ou plateforme → Lien CSV direct** : coller par exemple
  `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv`, puis
  **Télécharger les données**. Les liens de page GitHub sont convertis en liens bruts.
* **Lien ou plateforme → OpenML** : saisir un nom (`titanic`) ou un identifiant (`40945`).
* **Créer un tableau** : modifier le tableau proposé, ajouter des lignes, puis analyser.
* Les colonnes texte (au plus 30 valeurs distinctes) sont encodées automatiquement en one-hot ;
  dans **Explorer → Nettoyer les données**, supprimer les doublons ou les lignes incomplètes.

## 7. Bonnes pratiques intégrées

* Imputation, normalisation et encodage sont **ajustés sur l’entraînement uniquement** (pipeline
  scikit-learn), puis appliqués au test : pas de fuite d’information.
* Découpage **groupé par enregistrement** pour l’audio.
* Chaque score est comparé à une **référence naïve** (classe majoritaire ou moyenne).
* Les **avertissements** d’entraînement (par exemple la non-convergence du réseau de neurones)
  sont affichés dans les résultats et enregistrés dans l’export.
* Les réglages par défaut reproduisent exactement les résultats validés par l’équipe.

## 8. Fonctionnement des algorithmes

L’onglet **Guide** et l’encadré **Fonctionnement du modèle** (dans Configurer) expliquent chaque
algorithme. Les textes sont définis dans `models/catalog.py`, avec les hyperparamètres réglables.

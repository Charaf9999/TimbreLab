# TimbreLab · Parcours audio et évaluation du Random Forest

## Du fichier WAV au genre prédit

Le même extracteur traite les fichiers GTZAN et les WAV importés dans TimbreLab. Il convertit les canaux en mono, rééchantillonne à 22 050 Hz et analyse jusqu'à 30 secondes. La fenêtre de calcul contient 2 048 échantillons, avec un pas de 512. Chaque extrait produit 16 variables : le tempo estimé en BPM, l'amplitude RMS moyenne, le centroïde spectral moyen en Hz et les moyennes de 13 coefficients MFCC qui décrivent l'enveloppe spectrale. Les identifiants et le genre sont exclus des variables d'entrée.

La préparation du corpus GTZAN a trouvé 1 000 fichiers et conservé 999 extraits de 10 genres. `jazz/jazz.00054.wav` est illisible. L'audit a trouvé 14 paires de doublons exacts, regroupées par `recording_id`.

## Évaluation sur un découpage commun

Le Random Forest scikit-learn comporte 300 arbres avec une graine de 42. Le pipeline partagé apprend l'imputation médiane sur les données d'entraînement. Le découpage stratifié par enregistrement donne 797 extraits d'entraînement et 200 de test. Les deux extraits identiques étiquetés rock et metal sont exclus, et aucun identifiant d'enregistrement ne figure dans les deux ensembles.

| Modèle | Exactitude | F1 macro |
|---|---:|---:|
| Classe majoritaire | 10,0 % | 0,018 |
| Régression logistique | 57,0 % | 0,559 |
| Arbre de décision | 37,5 % | 0,370 |
| Naïf bayésien gaussien | 42,0 % | 0,378 |
| SVM | 67,0 % | 0,669 |
| KNN | 58,0 % | 0,579 |
| Réseau de neurones | 61,5 % | 0,602 |
| Random Forest | 64,0 % | 0,633 |

Ces résultats décrivent les modèles sur ce test commun. Une sélection de modèle ou un réglage des hyperparamètres demanderait une validation par groupes dans les données d'entraînement. Le réseau de neurones a atteint sa limite de 1 000 itérations avec un avertissement de convergence. L'audit actuel couvre les doublons exacts. Les quasi-doublons et les artistes communs restent à vérifier.

## Deux extraits de test et une démonstration hors GTZAN

![Formes d'onde avec le temps en secondes et l'amplitude normalisée](figures/audio-journey-waveforms.png)

| Extrait | Genre de référence | Prédiction | BPM estimé | RMS moyenne | Centroïde moyen |
|---|---|---|---:|---:|---:|
| `classical.00004.wav` | Classical | Classical | 107,7 | 0,0423 | 1 706 Hz |
| `country.00016.wav` | Country | Jazz | 107,7 | 0,0798 | 1 426 Hz |
| `NocturneN20.wav` | Classical | Classical | 117,5 | 0,0290 | 708 Hz |

Les deux extraits GTZAN ont le même tempo estimé, mais leurs valeurs d'amplitude et de centroïde diffèrent. Le Random Forest prédit jazz pour six des vingt extraits country du test. Les moyennes sur l'extrait résument son énergie et son spectre, avec une perte d'information sur leur évolution dans le temps. Cet exemple illustre cette limite sans isoler la cause de l'erreur du modèle.

La prédiction de la Nocturne est une démonstration hors corpus, séparée des scores de test. Les 16 valeurs obtenues par import correspondent à celles de l'extracteur. Pour les deux extraits GTZAN, elles correspondent aussi à la table d'évaluation. Le modèle rechargé depuis l'export reproduit les trois prédictions.

## Reproduire la comparaison

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_basma data/examples/gtzan_features.csv --gtzan
```

Le script enregistre les scores dans `data/processed/basma_results/classification_comparison.csv`. Dans TimbreLab, importer le CSV GTZAN fourni, choisir `genre`, les 16 variables audio et le regroupement `recording_id`, puis lancer Random Forest. Dans les résultats, importer `NocturneN20.wav`, extraire ses caractéristiques et prédire son genre. L'export de session contient le pipeline ajusté et ses métadonnées.

**Contribution de Charaf** — Extraction WAV et schéma des 16 variables, préparation et audit GTZAN, configuration Random Forest, découpage par enregistrement, comparaison sur le découpage partagé et analyse de prédictions audio. L'évaluation utilise le pipeline supervisé de Basma et le parcours d'import et d'export de Chems.

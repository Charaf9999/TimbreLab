# TimbreLab Studio

A local data-science platform built with Streamlit. Import or create a dataset, explore it,
clean and prepare it, train a model, check the results and export everything. Music genre
recognition is the main case study: TimbreLab turns a WAV file into 16 audio measurements
and predicts its genre with a model trained on GTZAN. The platform works with any table.

Mini-project for the **Programmation avancée pour la Data Science** module (M112),
Master IDIA, 2026/2027.

![Results screen after training a Random Forest on GTZAN](docs/figures/app-results.jpg)

## Team

| Member | Part |
|---|---|
| AYOUB Chems Eddine | Interface (`app.py`, `timbrelab/`) |
| IFRINCHAOU Charaf Eddine | Audio: WAV feature extraction, GTZAN dataset and split, Random Forest (`audio/`) |
| IBENAHMED Basma | Supervised learning: preparation, models, metrics (`models/`) |
| EL HIRAJ Layla | Clustering and visualisations (`analysis/`) |

## What it does

The app has five steps, **Import → Explore → Configure → Results → Export**, plus a
**Guide** tab. The whole interface switches between English and French.

| Brief requirement | In TimbreLab |
|---|---|
| Create, import or extract data | CSV upload (comma, semicolon or tab; UTF-8 or Windows-1252), public CSV link, OpenML dataset, a table typed by hand, 7 built-in datasets, WAV feature extraction |
| Qualitative and quantitative data | Text columns with up to 30 categories are one-hot encoded automatically |
| Data visualisation | Row preview, column types, missing values, duplicates, distributions, correlation matrix, coloured scatter plot |
| Cleaning and preparation | Remove duplicates, columns or incomplete rows; median, mean or mode imputation; z-score, min–max or robust scaling. Preparation is fitted on the training rows only |
| Algorithms | See the table below |
| Validation | Held-out test split (grouped by recording for audio), 3/5/10-fold cross-validation, naive baselines, **Compare all models** |
| Results | Confusion matrix, per-class scores, frequent mistakes, feature importance, fitted curve and residuals, PCA cluster map, elbow and silhouette scan |
| Export | Predictions and metrics (CSV), charts (PNG), session details (JSON), trained model (`.joblib`), all in one session ZIP |
| Documentation | In-app Guide tab (EN/FR), [French user guide](docs/guide-utilisateur.md), this README |

### Algorithms

| Task | Models |
|---|---|
| Classification | Logistic regression, decision tree, Gaussian naive Bayes, SVM, KNN, neural network (MLP), Random Forest |
| Regression | Simple linear, multiple linear, polynomial (degree 2–5) |
| Clustering | K-means |

Every model has adjustable settings and a plain-language explanation in the app.

### Built-in datasets

GTZAN music genres (999 real clips), a 24-row synthetic music table for learning the
controls, restaurant tips, and scikit-learn's Iris, Wine, Breast cancer and Diabetes.

## Quick start (Windows)

Python 3.12 or newer. From the project folder, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the address Streamlit prints (usually http://localhost:8501). Stop it with Ctrl+C.
`requirements-lock.txt` pins the exact versions used to produce the results below.

In **cmd** instead of PowerShell, use `.venv\Scripts\python.exe` with the same arguments.

## Demo: classify a music genre

1. **Import** → *Built-in example* → **GTZAN music genres (999 real clips)**.
2. **Explore**: check 999 rows, 19 columns and 10 genres.
3. **Configure**: task *Classification*, target `genre`, model **Random Forest**,
   cross-validation **5 folds**. The 16 audio features and the `recording_id` grouping
   are selected automatically. Click **Run analysis**.
4. **Results**: 64.0 % accuracy, cross-validation 61.0 % ± 2.7, confusion matrix and
   feature importance. **Compare all models** ranks all seven classifiers.
5. **Results → Listen, measure, predict**: upload a WAV, click **Extract WAV features**,
   then **Predict WAV genre**.
6. **Export**: download the session ZIP and open `01-start-here.txt`.

The synthetic *Music genres* example is for learning the controls only. The app refuses
to predict a real WAV with a model trained on it.

## Results on GTZAN

999 usable clips in 10 genres (one jazz file is unreadable). 14 exact duplicate pairs share
a `recording_id`, so both copies always land on the same side of the split. One pair is
labelled both rock and metal and is excluded. Split: 797 training clips, 200 test clips.

| Model | 5-fold CV accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Random Forest (300 trees) | 61.0 % ± 2.7 | 64.0 % | 0.633 |
| Neural network (MLP) | 58.7 % ± 3.3 | 61.5 % | 0.602 |
| SVM (RBF kernel) | 58.0 % ± 3.3 | 67.0 % | 0.669 |
| KNN | 57.2 % ± 1.0 | 58.0 % | 0.579 |
| Logistic regression | 55.8 % ± 2.3 | 57.0 % | 0.559 |
| Decision tree | 40.7 % ± 2.6 | 37.5 % | 0.370 |
| Gaussian naive Bayes | 39.6 % ± 1.1 | 42.0 % | 0.378 |
| Majority-class baseline | — | 10.0 % | 0.018 |

Random Forest is chosen because it ranks first in cross-validation on the training clips;
the test set is used once, to confirm. Its most frequent mistake is country predicted as jazz
(6 of 20 clips). A Chopin Nocturne (No. 20) recording, outside the corpus, is predicted as
classical, and the model reloaded from the export gives the same answer.

The full audio write-up is in French: [`docs/audio-journey.md`](docs/audio-journey.md).

### From WAV to 16 features

Mono, resampled to 22,050 Hz, first 30 seconds, 2,048-sample window, 512-sample hop.
Features: estimated tempo (BPM), mean RMS energy, mean spectral centroid (Hz) and the
means of 13 MFCCs. Files shorter than one second, unreadable or silent are rejected.
The same extractor (`audio/features.py`) builds the GTZAN table and reads uploaded WAVs.

## Limits

- Features are averaged over the clip, so changes over time are lost.
- The duplicate audit catches exact copies only; near-duplicates and shared artists are not checked.
- Results come from one corpus (GTZAN). The Nocturne is a single outside example, not a second test set.
- The app accepts files up to 20 MB, 100,000 rows and 200 columns.

## Project structure

| Path | Role |
|---|---|
| `app.py` | Streamlit app: import, exploration, configuration, navigation |
| `timbrelab/` | Interface modules: results and export, charts, data sources, Guide tab, EN/FR text, header |
| `assets/studio.css`, `.streamlit/config.toml` | Look and theme |
| `audio/` | WAV feature extraction, GTZAN batch preparation, shared split, Random Forest |
| `models/` | Preparation pipeline, supervised training and comparison, hyperparameter catalogue |
| `analysis/` | K-means, k scan, clustering and supervised visualisations |
| `data/examples/` | GTZAN features and audit, synthetic examples, Nocturne reference row |
| `docs/` | User guide (FR), audio report, clustering report, team brief |
| `tests/` | Automated tests |
| `scripts/` | Source packaging and audio reference check |

### Using the modules from Python

```python
from audio import AUDIO_FEATURES, extract_audio_features
from models import train_supervised, compare_models
from analysis import run_clustering, scan_k

result = train_supervised(table, "classification", "genre", AUDIO_FEATURES, "random_forest",
                          group_column="recording_id", use_gtzan_split=True, cv_folds=5)
```

Training and clustering return a dictionary with `pipeline`, `metrics`, `predictions` and
`metadata`. The exported `06-fitted-model.joblib` holds the fitted pipeline and its metadata.
Load only `.joblib` files your team produced: joblib can run code when loading.

```python
import joblib, pandas as pd
from timbrelab.audio_upload import predict_audio

saved = joblib.load("06-fitted-model.joblib")
print(predict_audio(saved, pd.read_csv("timbrelab_wav_features.csv")))
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

84 tests cover CSV limits, data leakage between predictors and target, the GTZAN split,
model training, clustering, charts, the interface flow, both languages and the export.

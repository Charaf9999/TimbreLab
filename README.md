# TimbreLab Studio

A local workspace for music classification and audio feature analysis. Import a CSV
of music features, inspect its columns, configure an analysis, and export a session.

## Workspace

The workspace has five steps: **Import → Explore → Configure → Results → Export**.

- One clearly labelled synthetic music example and a local CSV import panel.
- Comma, semicolon and tab separators; UTF-8 and Windows-1252 input.
- Row preview, column types, missing values, duplicate counts and numeric summaries.
- Numeric distributions and category counts, with CSV and PNG downloads.
- Genre classification, audio regression (tempo/BPM by default) and clustering of music clips.
- Target/ID exclusion, numeric predictor selection, input checks and grouped-split selection.
- Results with score explanations, a task-specific chart and a table.
- Individual downloads and a session ZIP with a numbered Start Here guide.
- Configuration download and clearing of previous results when analysis inputs change.

**Preview sample results** opens a separate walkthrough with illustrative predictions.
Its exports are labelled as a sample session. Supervised training, clustering and single-WAV extraction are connected.

## Setup on Windows

Use Python 3.12 or newer. The current integration machine uses Python 3.14.3.
Install `requirements.txt`, including librosa and soundfile for WAV extraction.
Allow sufficient free disk space for the scientific Python dependencies.
`requirements-lock.txt` records the installed versions from this integration machine.
Use it instead of `requirements.txt` when reproducing that environment.
In VS Code, use **File → Open Folder** to open this project. Open a PowerShell
terminal from **Terminal → New Terminal** and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

These commands do not require activating the environment. Open the local address
printed by Streamlit, usually http://localhost:8501. Stop the app with Ctrl+C.

With the environment activated, you can also run:

```text
streamlit run app.py
```

## First walkthrough

1. In **Import**, choose a local CSV or select the **Music genres** example.
2. Click **Explore dataset**. Inspect the rows and missing-value summary, and download a chart.
3. Open **Configure**. Classification should select `genre`, the 16 audio predictors
   and `recording_id` for grouped splitting. IDs and the target are excluded.
4. Click **Preview sample results** to see scores, the chart and predictions.
5. Click **Open Export**. Download the session pack and open `01-start-here.txt`.
6. In **Configure**, choose **Regression**. The music example selects `tempo_bpm`
   as the target. Simple/polynomial regression starts with `rms_mean` as its one
   predictor; multiple regression starts with the other 15 audio features.
   The target, `genre` and IDs are excluded. Keep `recording_id` for grouped splitting.
7. Use **CSV import options** if the separator or encoding is different.

The music table is synthetic. A BPM regression setup demonstrates the workflow;
it does not establish that these predictors can reliably estimate tempo in real music.
Training uses fitted preprocessing pipelines and held-out recording groups.

## Studio appearance

An original vinyl-record illustration sets the studio's amber, sage and charcoal
palette. The artwork floats gently and shifts as you navigate, with soft panel
entrances, animated sound-wave decoration and responsive cards. The hero becomes
more compact after Import to leave room for your work.

Ambient motion is enabled automatically, with no interface toggle. The interface
respects your device's reduced-motion setting. The artwork,
fonts and effects need no external image or font service. Visual motion is
decorative; it does not play audio or indicate model activity.

## Project structure

| File | What it controls |
| --- | --- |
| `app.py` | Import, exploration, navigation and model settings |
| `assets/studio.css` | Layout, colors, responsive styling and motion |
| `assets/studio-atmosphere.png` | Original vinyl-record background artwork |
| `timbrelab/studio.py` | Animated illustrated header and shared headings |
| `.streamlit/config.toml` | Theme colors and local app settings |
| `timbrelab/results.py` | Results screen, file downloads and session ZIP |
| `timbrelab/charts.py` | Exploration and result charts |

The app supports up to 20 MB, 100,000 rows and 200 columns. Numeric predictors are
supported in this version. Text target labels are supported for classification;
text predictors need a future encoding workflow. Columns ending in `_id` and
standard ID names are automatically excluded. Mark other identifier columns manually.

## Backend interfaces

The interface calls these shared entry points:

```python
audio.extract_audio_features(wav_path)
models.train_supervised(table, task, target, features, model_name, group_column=None)
analysis.run_clustering(table, features, k)
```

Training and clustering return a dictionary with `pipeline`, `metrics`,
`predictions` and `metadata`. Supervised prediction rows contain `row_id`, `actual`
and `predicted`; clustering rows contain `row_id` and `cluster`. Metadata records
the task, model name, ordered feature names and settings. The fitted pipeline
must support `predict()`.

The single 16-feature schema is defined in `audio/schema.py` and re-exported by
`audio`, `audio.features` and `timbrelab/contracts.py`. Result validation stays in
`timbrelab/contracts.py`. The UI never assigns an audio version to an unverified
fitted model: the trainer must return `feature_version: audio_v1`, ordered `features`
and the `genre` target. WAV prediction also checks the fitted pipeline's input names
when available. Synthetic walkthroughs cannot be used to predict real WAV genres.

## Checks

Install test dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

The audio dependencies were installed with
`.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt`;
`.\.venv\Scripts\python.exe -m pip check` verifies dependency consistency.

Tests cover CSV boundaries, predictor leakage, configuration invalidation, interface
navigation, real model workflows, grouped evaluation and fitted-model exports.
Test-only outputs are never used as application demo results.

## Source package

Repository: [Charaf9999/TimbreLab](https://github.com/Charaf9999/TimbreLab).

Build the source-only package with:

```powershell
.\.venv\Scripts\python.exe scripts/package_source.py
```

The result is `output/TimbreLab-ui-studio.zip`, with a SHA-256 source manifest.
Generated packages, the virtual environment, caches and local secrets are excluded
from Git. The ZIP contains the application source, bundled artwork, tests and
example music data.

## Real dataset integration

In **Import**, upload `data/examples/gtzan_features.csv` with the normal CSV uploader.
This is the real GTZAN feature dataset, separate from the synthetic Music genres
walkthrough. **Explore** shows 999 rows, 19 columns and 10 genres: jazz has 99 clips;
each other genre has 100. The default chart shows genre counts and downloads as PNG.

`data/examples/gtzan_audit.json` records the handoff audit and the CSV SHA-256. Its
local machine path has been removed. The original audit remains in the local handoff
folder. Preparation found 1,000 WAVs and skipped `jazz/jazz.00054.wav` because the
WAV reader reported **bad data offset**. The audit is displayed only when the
uploaded CSV bytes match its recorded hash.

For classification, select `genre`, all 16 ordered `audio_v1` features and
`recording_id` grouping. `clip_id`, `recording_id` and `genre` are excluded from
predictors. Fourteen exact duplicate pairs share recording IDs, leaving 985 groups.
This grouping covers exact decoded-audio duplicates only. Near duplicates and
repeated artists still need review before final evaluation. For numeric regression,
start with `tempo_bpm` as target and `rms_mean` as the simple-regression predictor,
or use the other 15 features for multiple regression. Keep recording grouping.
Clustering excludes genre and both IDs.

## WAV extraction and model reuse

Open **Results → Listen, measure, predict**, choose a WAV and click **Extract WAV
features**. Playback and the 16-feature CSV download work independently of model
training. Uploads are capped at 20 MB; temporary WAV files are closed before reading
and removed after success or failure. Unreadable, silent, empty and short clips
produce a message. Extraction uses mono audio at 22,050 Hz, the first 30 seconds,
a 2,048-sample window, a 512-sample hop and 13 MFCCs. Minimum length is one second.
Tempo may be missing. **Predict WAV genre** requires a compatible trained model.

Audio preparation uses `audio/features.py` for single clips and `audio/batch.py`
for labelled genre folders. Both share `audio/schema.py` and the same calculations.
Run `python -m audio.batch data/raw/genres --output-folder data/processed` to
prepare a local collection. See the [dataset preparation instructions](https://github.com/Charaf9999/TimbreLab/blob/fb5350dc15c15eb48c38c8bf197a60e328802c77/docs/audio-dataset.md).

With the matching Nocturne WAV, compare all 16 values through the
same temporary-file path used by the uploader (relative tolerance 1e-5, absolute
tolerance 1e-6):

```powershell
.\.venv\Scripts\python.exe scripts/compare_audio_reference.py "C:\path\NocturneN20.wav"
```

The command prints the reference, upload value, absolute difference and match flag
for each feature; it fails if any feature falls outside the tolerances. It has not
yet been run on the actual Nocturne recording in this checkout.

Exported `06-fitted-model.joblib` stores both `pipeline` and `metadata`. To reuse a
trusted team-generated model in Python with the same dependencies:

```python
import joblib
import pandas as pd
from timbrelab.audio_upload import predict_audio

saved = joblib.load("06-fitted-model.joblib")
row = pd.read_csv("timbrelab_wav_features.csv")
print(predict_audio(saved, row))
```

## Available analyses

Classification includes logistic regression, decision tree, Gaussian Naive Bayes,
SVM, K-nearest neighbours, Random Forest and a neural network. Regression includes
simple linear, multiple linear and polynomial models. Clustering uses K-means with
imputation and scaling. Run each analysis from Configure and view scores,
predictions and fitted model metadata in Results. Export saves the fitted pipeline
and metadata together.

GTZAN classification uses the shared recording split, with 797 training clips,
200 held-out clips and two excluded clips from a conflicting rock/metal group.
Preprocessing is fitted on training rows. Other supervised tables use a reproducible
split, grouped by the selected column when supplied. Report evaluation scores with
the dataset and split metadata. Exact duplicate grouping does not resolve all
near duplicates or shared artists.

## Verification and delivery

Run `.\.venv\Scripts\python.exe -m pytest tests -q` for model,
interface and export checks. Run `python scripts/package_source.py` to build the
source package with examples and setup instructions. The source package excludes
virtual environments, raw audio and private notes.

For acceptance on another computer, extract the package, create an environment,
install requirements and run Streamlit. Upload the real CSV, run classification,
BPM regression and clustering, then extract a WAV and predict its genre. Open the
exported CSV and PNG and reload the pipeline with its metadata to reproduce a
prediction. The matching Nocturne recording is required for reference comparison.

All seven classifiers, three regressions and K-means were exercised with the real
GTZAN feature table during integration. Random Forest export/reload reproduced
a prediction and exported CSV/PNG files opened successfully. The neural network
reached its 1,000-iteration limit, so its fit carries a convergence warning.

"""Where a dataset can come from: bundled files, public platforms, or typed by hand.

Every source returns CSV bytes so the rest of the studio (hashing, audit matching,
fingerprints and exports) treats them exactly like an uploaded CSV.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd

from timbrelab.data import MAX_BYTES

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "data" / "examples"

# label -> (loader kind, argument, suggested target, suggested task, description)
BUILT_IN = {
    "Music genres": (
        "file", "audio_fixture.csv", "genre", "classification",
        "24 invented rows to learn the interface quickly."),
    "GTZAN music genres (999 real clips)": (
        "file", "gtzan_features.csv", "genre", "classification",
        "16 audio features extracted from the GTZAN collection; 10 genres, audited duplicates."),
    "Restaurant tips (regression)": (
        "file", "basma_regression_demo.csv", "tip", "regression",
        "Predict the tip from the bill and party size: simple, multiple and polynomial regression."),
    "Iris flowers (scikit-learn)": (
        "sklearn", "iris", "species", "classification",
        "150 flowers, 4 measurements, 3 species. The classic classification example."),
    "Wine cultivars (scikit-learn)": (
        "sklearn", "wine", "cultivar", "classification",
        "178 wines, 13 chemical measurements, 3 cultivars."),
    "Breast cancer diagnosis (scikit-learn)": (
        "sklearn", "breast_cancer", "diagnosis", "classification",
        "569 tumours, 30 measurements, benign or malignant."),
    "Diabetes progression (scikit-learn)": (
        "sklearn", "diabetes", "progression", "regression",
        "442 patients, 10 measurements, disease progression after one year."),
}


def _sklearn_table(name: str) -> pd.DataFrame:
    from sklearn import datasets

    loader = {"iris": datasets.load_iris, "wine": datasets.load_wine,
              "breast_cancer": datasets.load_breast_cancer, "diabetes": datasets.load_diabetes}[name]
    bunch = loader(as_frame=True)
    table = bunch.frame.copy()
    target = {"iris": "species", "wine": "cultivar", "breast_cancer": "diagnosis",
              "diabetes": "progression"}[name]
    table = table.rename(columns={"target": target})
    if name != "diabetes":
        table[target] = [str(bunch.target_names[i]) for i in table[target]]
    table.columns = [str(c).strip().replace(" ", "_").replace("(", "").replace(")", "") for c in table.columns]
    return table


def built_in_csv(label: str) -> tuple[bytes, str]:
    """Return (CSV bytes, filename) for a bundled dataset."""
    kind, argument, *_ = BUILT_IN[label]
    if kind == "file":
        return (EXAMPLES_DIR / argument).read_bytes(), argument
    return _sklearn_table(argument).to_csv(index=False).encode("utf-8"), f"{argument}.csv"


def fetch_url_csv(url: str, timeout: float = 20.0) -> tuple[bytes, str]:
    """Download a public CSV (GitHub raw, data.gouv.fr, UCI, Kaggle direct links…)."""
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Enter a full http:// or https:// link to a CSV file.")
    if parsed.netloc == "github.com" and "/blob/" in parsed.path:
        # A GitHub page link is HTML; the raw link is the file itself.
        url = f"https://raw.githubusercontent.com{parsed.path.replace('/blob/', '/', 1)}"
    request = Request(url, headers={"User-Agent": "TimbreLab-student-app"})
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - user-chosen public URL
            content = response.read(MAX_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"Could not download this link: {exc}") from exc
    if len(content) > MAX_BYTES:
        raise ValueError("The file at this link is larger than 20 MB.")
    if content.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        raise ValueError("This link returns a web page, not a CSV. Use the direct/raw file link.")
    name = Path(urlparse(url).path).name or "downloaded.csv"
    return content, name


def fetch_openml_csv(dataset: str) -> tuple[bytes, str, str | None]:
    """Download an OpenML dataset by name or numeric ID; returns (bytes, name, target)."""
    from sklearn.datasets import fetch_openml

    dataset = (dataset or "").strip()
    if not dataset:
        raise ValueError("Enter an OpenML dataset name (e.g. titanic) or ID (e.g. 40945).")
    options = {"data_id": int(dataset)} if dataset.isdigit() else {"name": dataset, "version": 1}
    try:
        bunch = fetch_openml(as_frame=True, parser="auto", **options)
    except Exception as exc:  # network errors, unknown names, parser errors
        raise ValueError(f"OpenML could not provide this dataset: {exc}") from exc
    table = bunch.frame
    target = bunch.target.name if getattr(bunch.target, "name", None) else None
    content = table.to_csv(index=False).encode("utf-8")
    if len(content) > MAX_BYTES:
        raise ValueError("This OpenML dataset is larger than 20 MB.")
    return content, f"openml_{dataset}.csv", target


STARTER_TABLE = pd.DataFrame({
    "tempo_bpm": [72.0, 128.0, 95.0, 140.0, 60.0, 120.0],
    "loudness": [0.05, 0.22, 0.12, 0.25, 0.03, 0.18],
    "brightness_hz": [900.0, 2600.0, 1500.0, 3000.0, 700.0, 2200.0],
    "genre": ["classical", "rock", "jazz", "metal", "classical", "pop"],
})


def table_csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode("utf-8")

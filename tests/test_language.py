"""Language changes preserve model inputs and completed analysis results."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_language_switch_preserves_analysis():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=45).run()
    app.file_uploader(key="csv_upload").set_value(
        ("gtzan_features.csv", (root / "data/examples/gtzan_features.csv").read_bytes(), "text/csv")
    ).run()
    model = next(widget for widget in app.selectbox if widget.label == "Model")
    model.set_value("Random Forest").run()
    app.button(key="language_switch").click().run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Importer", "Explorer", "Configurer", "Résultats", "Exporter", "Guide"]
    assert next(widget for widget in app.selectbox if widget.label == "Modèle").value == "Random Forest"
    next(button for button in app.button if button.label == "Lancer l’analyse").click().run()
    assert not app.exception
    result = app.session_state["result"]
    assert result["metadata"]["training_rows"] == 797
    assert any("Forêt aléatoire" in message.value for message in app.success)
    next(button for button in app.button if button.label == "Ouvrir les exports").click().run()
    assert app.session_state["studio_stage"] == "Exporter"
    app.button(key="language_switch").click().run()
    assert not app.exception
    assert app.session_state["studio_stage"] == "Export"
    assert app.session_state["result"]["metrics"] == result["metrics"]

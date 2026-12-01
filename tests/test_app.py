"""Tests for the Streamlit application UI logic, form flow, and all 4 dashboard tabs."""

from contextlib import nullcontext

import pandas as pd

import app
from src.config import CLASS_LABELS, PROJECT_ROOT
from src.inference import predict_student


class _FakeStreamlit:
    """Lightweight deterministic Streamlit test double that exercises every tab."""

    def __init__(self, submit_form: bool = True, preset: str | None = None):
        self.submit_form = submit_form
        self.preset = preset
        self.titles: list[str] = []
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.successes: list[str] = []
        self.tab_labels: list[str] = []
        self.metrics: list[tuple[str, str]] = []
        self.dataframes: list[pd.DataFrame] = []
        self.images: list[str] = []
        self.downloads: list[str] = []
        self.bar_charts: list[pd.DataFrame] = []

    def set_page_config(self, **kwargs):
        return None

    def title(self, text):
        self.titles.append(text)

    def markdown(self, text):
        return None

    def info(self, text):
        return None

    def caption(self, text):
        return None

    def subheader(self, text):
        return None

    def error(self, text):
        self.errors.append(text)

    def warning(self, text):
        self.warnings.append(text)

    def success(self, text):
        self.successes.append(text)

    def metric(self, label, value):
        self.metrics.append((str(label), str(value)))

    def columns(self, spec):
        count = spec if isinstance(spec, int) else len(spec)
        return [self for _ in range(count)]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def tabs(self, labels):
        self.tab_labels = list(labels)
        return [nullcontext() for _ in labels]

    def form(self, key):
        return nullcontext()

    def selectbox(self, label, options, index=0, format_func=None):
        if self.preset and "ejemplo" in label.lower():
            return self.preset
        return options[index]

    def multiselect(self, label, options, default=None):
        return default if default is not None else list(options)

    def radio(self, label, options, index=0, horizontal=False):
        return options[index]

    def number_input(self, label, min_value=0, max_value=100, value=0):
        return value

    def slider(self, label, min_value=1, max_value=5, value=3):
        return value

    def file_uploader(self, label, type=None):
        return None

    def form_submit_button(self, label, type=None):
        return self.submit_form

    def dataframe(self, df, use_container_width=False):
        self.dataframes.append(df)

    def bar_chart(self, df):
        self.bar_charts.append(df)

    def image(self, path, caption=None, use_container_width=False):
        self.images.append(str(path))

    def download_button(self, label, data, file_name, mime):
        self.downloads.append(file_name)


def test_app_preset_profiles_produce_distinct_valid_predictions():
    model = app.get_model()
    levels = {}
    for name, profile in app.PRESET_PROFILES.items():
        res = predict_student(profile, model=model)
        assert res["predicted_level"] in CLASS_LABELS
        levels[name] = res["predicted_level"]

    assert levels["Perfil de riesgo académico (ejemplo)"] == "Bajo"
    assert levels["Perfil regular con seguimiento (ejemplo)"] == "Medio"
    assert levels["Perfil satisfactorio / alto (ejemplo)"] == "Alto"


def test_app_main_renders_all_tabs_and_executes_prediction(tmp_path, monkeypatch):
    temp_log = tmp_path / "prediction_logs.jsonl"
    monkeypatch.setattr("src.monitoring.PREDICTION_LOG_PATH", temp_log)

    fake_st = _FakeStreamlit(
        submit_form=True,
        preset="Perfil de riesgo académico (ejemplo)",
    )
    monkeypatch.setattr(app, "st", fake_st)

    app.main()

    assert len(fake_st.titles) == 1
    assert "Rendimiento Académico" in fake_st.titles[0]
    assert len(fake_st.tab_labels) == 5
    assert len(fake_st.metrics) >= 8  # top KPIs + batch KPIs + EDA KPIs
    assert len(fake_st.errors) >= 1  # risk profile predicts Bajo -> st.error
    assert any("BAJO" in msg for msg in fake_st.errors)
    assert len(fake_st.bar_charts) == 1
    assert len(fake_st.images) == 8  # 4 EDA + 4 evaluation charts
    assert "reporte_predicciones_rendimiento.csv" in fake_st.downloads
    assert temp_log.exists()
    assert (PROJECT_ROOT / "app.py").exists()

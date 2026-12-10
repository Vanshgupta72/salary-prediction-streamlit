from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_saved_salary_model_loads_and_predicts():
    model_path = ROOT / "models" / "salary_model.pkl"
    assert model_path.is_file(), "Train the model before running this test."

    model = joblib.load(model_path)
    sample = pd.DataFrame({"YearsExperience": [1.0, 5.0]})
    predictions = model.predict(sample)

    assert len(predictions) == 2
    assert all(pd.notna(value) for value in predictions)


def test_streamlit_app_renders_and_predicts_salary():
    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    assert len(app.number_input) == 1
    assert len(app.button) == 1

    app.button[0].click().run()

    assert not app.exception
    assert len(app.success) == 1
    assert "Predicted Salary" in app.success[0].value


def test_streamlit_app_loads_model_from_project_path_outside_repo_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception
    assert len(app.number_input) == 1

    app.button[0].click().run()
    assert not app.exception
    assert len(app.success) == 1

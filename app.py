from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "salary_model.pkl"

st.title("Salary Predictor")
st.write("Enter your years of experience to predict the salary:")


@st.cache_resource
def load_model():
    """Load the trusted project model independently of the launch directory."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Trained salary model is missing. Run MAIN.PY to create it."
        )
    model = joblib.load(MODEL_PATH)
    if not callable(getattr(model, "predict", None)):
        raise TypeError("The saved salary artifact does not provide predict().")
    return model


try:
    model = load_model()
except Exception:
    st.error(
        "The salary model could not be loaded. Verify models/salary_model.pkl "
        "or run MAIN.PY to retrain it."
    )
    st.stop()

experience = st.number_input(
    "Years of experience",
    min_value=0.0,
    max_value=50.0,
    value=1.0,
    step=1.0,
)
st.write("Experience entered:", experience)

if st.button("Predict salary"):
    sample = pd.DataFrame({"YearsExperience": [experience]})
    prediction = float(model.predict(sample)[0])
    if not np.isfinite(prediction) or prediction < 0:
        st.error("The model returned an invalid salary estimate.")
    else:
        st.success(f"Predicted Salary: ₹{prediction:,.2f}")

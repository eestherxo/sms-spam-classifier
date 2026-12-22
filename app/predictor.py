
from pathlib import Path
import joblib
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "MLP Neural Network": "mlp_classifier.pkl"
}


@st.cache_resource
def load_model(model_path):
    """Load and cache a trained model pipeline."""
    return joblib.load(model_path)


def get_models():
    """Return saved models models that have been saved to the models folder."""
    available = {}

    for model_name, filename in MODEL_FILES.items():
        path = MODEL_DIR / filename

        if path.exists():
            available[model_name] = path

    return available


def predict_message(model, message):
    """Generate a prediction and optional probability for one SMS."""

    prediction = model.predict([message])[0]

    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([message])[0]

        classes = list(model.classes_)

        if prediction in classes:
            prediction_index = classes.index(prediction)
            probability = probabilities[prediction_index]

    return {
        "label": str(prediction),
        "probability": probability
    }

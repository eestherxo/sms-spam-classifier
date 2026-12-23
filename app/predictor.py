
from pathlib import Path
import joblib
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
LABEL_ENCODER_PATH = PROJECT_ROOT / "data" / "processed" / "label_encoder.joblib"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "MLP Neural Network": "neural_network.pkl"
}


@st.cache_resource
def load_model(model_path):
    """Load and cache a trained model pipeline."""
    return joblib.load(model_path)


@st.cache_resource
def load_label_encoder():
    """Load and cache the fitted target label encoder."""
    return joblib.load(LABEL_ENCODER_PATH)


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
    label = load_label_encoder().inverse_transform([prediction])[0]

    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([message])[0]

        classes = list(model.classes_)

        if prediction in classes:
            prediction_index = classes.index(prediction)
            probability = probabilities[prediction_index]

    return {
        "label": str(label),
        "probability": probability
    }

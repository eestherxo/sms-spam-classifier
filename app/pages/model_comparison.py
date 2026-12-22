
import json
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_ROOT / "results" / "model_metrics.json"

st.title("Model Comparison")


st.write(
    """
    Compare the performance of Logistic Regression, Random Forest,
    and the MLP Neural Network on the SMS spam classification 
    """
)

st.divider()


# load evaluation results for models
def load_results():

    if not RESULTS_FILE.exists():
        return None

    try:
        with open(RESULTS_FILE, "r") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        st.error("Error reading model metrics file")
        return None


results = load_results()


if results is None:

    st.info(
        "Evaluation results will become available once the model metrics are supplied "
    )

else:

    models = results.get("models", {})

    st.caption(
        f"Evaluation dataset: {results.get('evaluation_split', 'Not specified').upper()}"
    )

    available_models = {}

    for model_name, metrics in models.items():

        accuracy = metrics.get("accuracy")
        macro_f1 = metrics.get("macro_f1")

        if accuracy is not None and macro_f1 is not None:
            available_models[model_name] = metrics

    if not available_models:

        st.info("No complete model evaluation results are available yet.")

    else:

        # overall performance
        st.header("Overall Model Performance")

        columns = st.columns(len(available_models))

        for column, (model_name, metrics) in zip(
            columns, available_models.items()
        ):

            with column:

                st.subheader(model_name)

                st.metric(
                    "Accuracy",
                    f"{metrics['accuracy']:.2%}"
                )

                st.metric(
                    "Macro-F1",
                    f"{metrics['macro_f1']:.2%}"
                )

        st.divider()

        # performance comparison chart
        st.header("Performance Comparison")

        comparison_data = pd.DataFrame(
            {
                model_name: {
                    "Accuracy": metrics["accuracy"],
                    "Macro-F1": metrics["macro_f1"]
                }
                for model_name, metrics in available_models.items()
            }
        ).T

        st.bar_chart(
            comparison_data,
            y=["Accuracy", "Macro-F1"],
            y_label="Score",
            x_label="Model",
            height=350
        )

        st.caption(
            "Higher scores indicate better performance\n"
            "Macro-F1 gives equal weight to the ham and spam classes"
        )

        st.divider()

        # precision, recall and F1
        st.header("Class-Level Performance")

        for model_name, metrics in available_models.items():

            with st.expander(model_name):

                classes = metrics.get("classes", {})

                if classes:

                    class_data = pd.DataFrame(classes).T

                    class_data.index.name = "Class"

                    st.dataframe(
                        class_data.style.format("{:.2%}"),
                        use_container_width=True
                    )

                else:
                    st.info("Class-level metrics are not available")

        st.divider()

        # confusion matrix
        st.header("Confusion Matrices")

        for model_name, metrics in available_models.items():

            with st.expander(model_name):

                matrix_data = metrics.get("confusion_matrix")

                if matrix_data:

                    labels = matrix_data["labels"]
                    values = matrix_data["values"]

                    matrix = pd.DataFrame(
                        values,
                        index=[
                            f"Actual {label}" for label in labels
                        ],
                        columns=[
                            f"Predicted {label}" for label in labels
                        ]
                    )

                    st.dataframe(
                        matrix,
                        use_container_width=True
                    )

                else:
                    st.info("Confusion matrix is not available")

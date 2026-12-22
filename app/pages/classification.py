import streamlit as st

from predictor import (
    get_models,
    load_model,
    predict_message
)


st.title("SMS Spam Detection")

st.write(
    "Analyse SMS messages using different classifiers to determine "
    "whether they are legitimate or spam"
)

st.divider()

st.header("Message Classification")

# message input
message = st.text_area(
    "SMS Message",
    placeholder="Type or paste your message here...",
    height=150,
    key="sms_input"
)

# analyse button
if st.button("Analyse Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a message before analysing")

    else:
        st.session_state["analyse_message"] = message


# prediction results
if st.session_state.get("analyse_message"):

    st.divider()

    st.header("Prediction Results")

    message = st.session_state["analyse_message"]

    available_models = get_models()

    if not available_models:
        st.warning(
            "Predictions will become available once trained models have been saved"
        )

    else:
        predictions = {}

        for model_name, model_path in available_models.items():

            try:
                model = load_model(
                    str(model_path)
                )

                result = predict_message(model, message)

                predictions[model_name] = result

            except Exception as error:
                st.error(
                    f"Could not load or run {model_name}: {error}"
                )

        if predictions:

            columns = st.columns(3)

            for column, (model_name, result) in zip(
                columns, predictions.items()
            ):

                with column:
                    st.markdown(f"### {model_name}")

                    if result["label"].lower() == "spam":
                        st.error("Spam")
                    elif result["label"].lower() == "ham":
                        st.success("Ham")
                    else:
                        st.info(result["label"])

                    if result["probability"] is not None:
                        st.metric(
                            "Predicted class probability",
                            f"{result['probability'] * 100:.1f}%"
                        )

            labels = [
                result["label"] for result in predictions.values()
            ]

            if len(labels) == 3 and len(set(labels)) == 1:
                st.success("All three models agree")
            elif len(labels) > 1:
                st.warning("The models disagree or some models are unavailable")
            else:
                st.info("Only one model is currently available")

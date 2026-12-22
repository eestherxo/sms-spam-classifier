import streamlit as st

st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)

classification_page = st.Page(
    "pages/classification.py",
    title="Message Classification",
    icon="💬",
    default=True
)


comparison_page = st.Page(
    "pages/model_comparison.py",
    title="Model Comparison",
    icon="📊"
)

navigation = st.navigation([
    classification_page,
    comparison_page
])

navigation.run()


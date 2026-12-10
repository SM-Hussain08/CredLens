# This will be the Streamlit interface for CredLens.
# TODO: Load saved artifacts, validate all 19 inputs, show predictions and explanations.
# Training should happen offline, never inside the app.
import streamlit as st

st.set_page_config(page_title="CredLens", layout="wide")
st.title("CredLens")
st.caption("Explainable Credit Risk Intelligence")
st.info("Project scaffold: prediction and explanation modules are not implemented yet.")

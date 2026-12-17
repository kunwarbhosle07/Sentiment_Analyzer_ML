import re
import joblib
import streamlit as st


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


model = joblib.load("sentiment_model.joblib")

st.title("Customer Feedback Sentiment Analysis")

review_input = st.text_area("Enter a customer review:")

if st.button("Predict"):
    if not review_input.strip():
        st.warning("Please enter a review before clicking Predict.")
    else:
        cleaned = clean_text(review_input)
        prediction = model.predict([cleaned])[0]
        st.success(f"Predicted Sentiment: {prediction.capitalize()}")

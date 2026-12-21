import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# Set up title and description
st.set_page_config(page_title="Movie Review Sentiment Analyzer", page_icon="🎬", layout="centered")
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review below to predict whether its sentiment is positive or negative.")

# Load the saved model and tf-idf vectorizer
@st.cache_resource
def load_artifacts():
    model = joblib.load('model.joblib')
    tfidf = joblib.load('tfidf.joblib')
    return model, tfidf

try:
    model, tfidf = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}. Please ensure 'model.joblib' and 'tfidf.joblib' are in the same directory.")
    st.stop()

# Preprocessing logic
def clean_text(text):
    # Remove HTML Tags
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    # Lowercase & strip whitespace
    text = text.lower().strip()
    # Remove special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

# User Input
user_review = st.text_area("Write your review here:", height=150, placeholder="This movie was absolutely amazing...")

if st.button("Predict Sentiment", use_container_width=True):
    if user_review.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # Clean and vectorize input
        cleaned = clean_text(user_review)
        vectorized = tfidf.transform([cleaned])

        # Model Inference
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]

        # Display Results
        st.markdown("--- ")
        if prediction == 1:
            st.success(f"### 🟢 Positive Review (Confidence: {probabilities[1]:.2%})")
        else:
            st.error(f"### 🔴 Negative Review (Confidence: {probabilities[0]:.2%})")

        # Progress bars for visual representation
        st.write("**Confidence breakdown:**")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Negative Sentiment")
            st.progress(float(probabilities[0]))
        with col2:
            st.write("Positive Sentiment")
            st.progress(float(probabilities[1]))

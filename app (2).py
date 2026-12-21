import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# Load the saved artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load('model.joblib')
    tfidf = joblib.load('tfidf.joblib')
    return model, tfidf

try:
    model, tfidf = load_artifacts()
except Exception as e:
    st.error(f"Error loading models. Make sure model.joblib and tfidf.joblib are in the same directory. Details: {e}")

# Preprocessing logic
def preprocess_text(text):
    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    # Convert to lowercase and strip whitespaces
    text = text.lower().strip()
    # Remove non-alphanumeric characters
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# Streamlit UI UI
st.set_page_config(page_title="Movie Sentiment Analyzer", page_icon="🎬", layout="centered")

st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict its sentiment.")

user_review = st.text_area("Movie Review", placeholder="Type your review here...")

if st.button("Analyze Sentiment"):
    if user_review.strip() == "":
        st.warning("Please enter a valid review!")
    else:
        # Preprocess input
        cleaned_review = preprocess_text(user_review)
        
        # Vectorize input
        review_vector = tfidf.transform([cleaned_review])
        
        # Predict probabilities and final sentiment
        probability = model.predict_proba(review_vector)[0]
        prediction = model.predict(review_vector)[0]
        
        # Display result
        if prediction == 1:
            st.success(f"Positive Sentiment (Confidence: {probability[1]:.2%})")
        else:
            st.error(f"Negative Sentiment (Confidence: {probability[0]:.2%})")

        # Optional chart representation
        st.write("**Confidence Breakdown:**")
        st.progress(float(probability[1]))
        st.write(f"Negative: {probability[0]:.2%} | Positive: {probability[1]:.2%}")
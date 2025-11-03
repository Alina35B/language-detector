import streamlit as st
import joblib

# Load model
model = joblib.load("language_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("🌍 Simple Language Detector")
st.write("Enter a sentence and find out its language (English, French, or Spanish)!")

user_input = st.text_input("Type something:")

if st.button("Detect Language"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        X = vectorizer.transform([user_input])
        prediction = model.predict(X)[0]
        st.success(f"Detected Language: **{prediction}**")

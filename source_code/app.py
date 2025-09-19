import streamlit as st
import pickle

# Load model and vectorizer
model_path = r"C:\Users\HP\Desktop\projects_doing_vs_code\source_code\spam_model.pkl"
vectorizer_path = r"C:\Users\HP\Desktop\projects_doing_vs_code\source_code\vectorizer.pkl"

model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))

# App UI
st.title("📧 Spam Detection App")
st.write("Check if a message/email is Spam or Not Spam")

# User input
user_input = st.text_area("Enter your message:")

if st.button("Predict"):
    if user_input.strip() != "":
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]
        result = "🚨 Spam" if prediction == 1 else "✅ Not Spam"
        st.success(f"Prediction: {result}")
    else:
        st.warning("Please enter a message.")

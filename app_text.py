# Core Packages
import streamlit as st
import altair as alt
import pandas as pd
import numpy as np
import joblib
from PIL import Image

# Load the pre-trained SVM model and TF-IDF vectorizer
svm_model = joblib.load(open("svm_model.pkl", "rb"))
loaded_vectorizer = joblib.load(open("tfidf_vectorizer.pkl", "rb"))

# Prediction functions
def predict_emotions(docx):
    # Transform the input text using the loaded TF-IDF vectorizer
    transformed_text = loaded_vectorizer.transform([docx])
    results = svm_model.predict(transformed_text)
    return results[0]

def get_prediction_proba(docx):
    # Transform the input text using the loaded TF-IDF vectorizer
    transformed_text = loaded_vectorizer.transform([docx])
    # Use decision_function to get confidence scores
    decision_values = svm_model.decision_function(transformed_text)
    # Calculate probabilities from decision values
    proba = np.exp(decision_values) / np.sum(np.exp(decision_values), axis=1, keepdims=True)
    return proba


# Emotion-to-emoji dictionary
emotions_emoji_dict = {
    "anger": "😠",
    "disgust": "🤮",
    "fear": "😨😱",
    "happy": "🤗",
    "joy": "😂",
    "neutral": "😐",
    "sad": "😔",
    "sadness": "😔",
    "shame": "😳",
    "surprise": "😮"
}

def run_app_text():
    st.title("Text-Based Emotion Classifier")

    # Form for input
    with st.form(key='emotion_clf_form'):
        raw_text = st.text_area("Type Here")
        submit_text = st.form_submit_button(label='Submit')

    if submit_text:
        # Apply prediction functions
        prediction = predict_emotions(raw_text)
        probability = get_prediction_proba(raw_text)
        
        col1, col2 = st.columns(2)
        
        # Display prediction in col1
        with col1:
            st.success("Prediction")
            emoji_icon = emotions_emoji_dict.get(prediction, "")
            st.markdown(f"<h2 style='font-size:24px;'>{prediction}: {emoji_icon}</h2>", unsafe_allow_html=True)
            
            # Display confidence in a larger size
            confidence = round(np.max(probability) * 100, 1)
            st.markdown(f"<h3 style='font-size:20px;'>Confidence: {confidence}%</h3>", unsafe_allow_html=True)
            
            # Show title 'Your Emotion'
            st.success("Your Emotion")
            # Display corresponding image based on the emotion prediction
            image_path = f"UI_images/{prediction}.png"  # Ensure your image names match emotion names
            image = Image.open(image_path)
            st.image(image, width=300)  # Adjust the width if needed

        # Display probability chart in col2
        with col2:
            st.success("Prediction Probability")
            proba_df = pd.DataFrame(probability, columns=svm_model.classes_)
            proba_df_clean = proba_df.T.reset_index()
            proba_df_clean.columns = ["emotions", "probability"]
            fig = alt.Chart(proba_df_clean).mark_bar().encode(
                x='emotions', 
                y='probability', 
                color='emotions'
            )
            st.altair_chart(fig, use_container_width=True)

# Run the application
if __name__ == '__main__':
    run_app_text()

# Core Pkgs
import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import tensorflow as tf
import os
import altair as alt

# Load pre-trained model
model = tf.keras.models.load_model('6-class.keras')

# Define the class labels
class_labels = {
    0: "Angry",
    1: "Disgust",
    2: "Happy",
    3: "Neutral",
    4: "Sad",
    5: "Surprise"
}

# Emoji dictionary for emotions
emotions_emoji_dict = {
    "Angry": "😠",
    "Disgust": "🤮",
    "Happy": "🤗",
    "Neutral": "😐",
    "Sad": "😔",
    "Surprise": "😮"
}

def predict_expression(img):
    # Convert the image to grayscale
    img_gray = cv2.cvtColor(np.array(img), cv2.COLOR_BGR2GRAY)
    # Resize the image to match the input size expected by the model
    img_resized = cv2.resize(img_gray, (48, 48))
    # Reshape and normalize the image
    img_resized = img_resized.reshape(1, 48, 48, 1)
    img_resized = img_resized / 255.0
    # Predict the expression
    prediction = model.predict(img_resized)
    predicted_class = np.argmax(prediction)
    predicted_label = class_labels[predicted_class]
    confidence = prediction[0][predicted_class]
    return prediction[0], predicted_class, predicted_label, confidence

def run_app_image():
    st.title("Image-Based Facial Expression Recognition")

    # File uploader for images
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption='Uploaded Image', width=300)

        # Predict expression
        predictions, predicted_class, predicted_label, confidence = predict_expression(img)

        st.success("Prediction")
        emoji_icon = emotions_emoji_dict.get(predicted_label, "")
        st.markdown(f"<h2 style='text-align: center; font-size:24px;'>{predicted_label}: {emoji_icon}</h2>", unsafe_allow_html=True)
        confidence_percent = round(confidence * 100, 1)
        st.markdown(f"<h3 style='text-align: center; font-size:20px;'>Confidence: {confidence_percent}%</h3>", unsafe_allow_html=True)

        # Display corresponding image
        image_path = os.path.join("UI_images", f"{predicted_label.lower()}.png")
        if os.path.exists(image_path):
            st.image(image_path, caption=f"{predicted_label} Image", width=300)
        else:
            st.warning("No associated image found for the predicted emotion.")

        # Display probability chart
        st.success("Prediction Probability")
        proba_df = pd.DataFrame([predictions], columns=class_labels.values())
        proba_df_clean = proba_df.T.reset_index()
        proba_df_clean.columns = ["emotions", "probability"]
        fig = alt.Chart(proba_df_clean).mark_bar().encode(
            x='emotions',
            y='probability',
            color='emotions'
        ).properties(
            width=600,
            height=400
        ).configure_axis(grid=False).configure_view(strokeWidth=0)
        st.altair_chart(fig, use_container_width=True)

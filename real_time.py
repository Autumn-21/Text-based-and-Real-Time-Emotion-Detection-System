import streamlit as st
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import cv2
import numpy as np

# Load face detection and emotion recognition models
face_classifier = cv2.CascadeClassifier(r'D:\MIIT\Machine Learning\MLProject Final Report\haarcascade_frontalface_default.xml')
classifier = load_model(r'D:\MIIT\Machine Learning\MLProject Final Report\6-class.keras')

emotion_labels = ['Angry', 'Disgust', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Function to detect emotions
def detect_emotions(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        if np.sum([roi_gray]) != 0:
            roi = roi_gray.astype('float') / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            prediction = classifier.predict(roi)[0]
            label = emotion_labels[prediction.argmax()]
            label_position = (x, y)
            cv2.putText(frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, 'No Faces', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return frame

# Streamlit app for real-time emotion detection
def run_app_real_time():
    st.title("Real-Time Emotion Detector")

    # Streamlit button to stop video
    stop = st.button("Stop Video")

    # Streamlit placeholder for the video stream
    stframe = st.empty()

    # Start video capture from the webcam
    cap = cv2.VideoCapture(0)

    # Stream video feed with emotion detection
    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            st.write("Unable to access the camera")
            break

        # Detect emotions in the frame
        frame = detect_emotions(frame)

        # Convert frame from BGR to RGB (Streamlit expects RGB)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Display the frame in the Streamlit app
        stframe.image(frame, channels="RGB")

        # Stop the video if the user presses the "Stop" button
        if stop:
            break

    # Release the video capture object and close windows
    cap.release()
    cv2.destroyAllWindows()
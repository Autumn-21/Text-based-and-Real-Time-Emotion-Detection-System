# Text-Based and Real-Time Emotion Detection System

A machine learning system that detects human emotion from two different input types: **written text** and **live facial expressions via webcam**. Built as a group project for a Bachelor's-level Machine Learning course, and wrapped in a single Streamlit web app with three modes to choose from.

## Features

- **Text-Based Emotion Classifier** — type in a sentence and get a predicted emotion (anger, joy, sadness, fear, surprise, disgust, shame, neutral) with a confidence score and probability breakdown per class.
- **Image-Based Facial Expression Recognition** — upload a photo and get the predicted facial emotion (angry, disgust, happy, neutral, sad, surprise).
- **Real-Time Emotion Detection** — turns on your webcam, detects faces frame-by-frame using Haar Cascade, and labels each detected face with its predicted emotion live.

## Tech Stack

- **Python**
- **scikit-learn** — SVM classifier for text emotion classification
- **TF-IDF (bi-grams)** — text feature extraction
- **TensorFlow / Keras** — CNN for facial expression recognition
- **OpenCV** — face detection (Haar Cascade) and webcam video processing
- **Streamlit** — web app / UI
- **pandas, NumPy, Altair** — data handling and visualization

## Models & Performance

**Text emotion classifier (SVM)**
- Trained on ~34,800 labeled text samples across 8 emotion classes (joy, sadness, fear, anger, surprise, neutral, disgust, shame), preprocessed with `neattext` (stopword/user-handle removal) and TF-IDF vectorization.
- Achieved **72% test accuracy** (73% precision, 72% recall, 71% F1-score) on a held-out test split, and ~62% average accuracy under 5-fold stratified cross-validation.

**Facial expression classifier (CNN)**
- A custom Convolutional Neural Network trained on ~24,700 grayscale 48x48 facial images across 6 emotion classes (angry, disgust, happy, neutral, sad, surprise), with data augmentation (rotation, shear, zoom, horizontal flip).
- Used for both the image-upload mode and the real-time webcam mode (paired with OpenCV's Haar Cascade for face detection).

## Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
pip install tensorflow keras opencv-python pillow neattext
```

### Running the app
```bash
streamlit run app.py
```
This opens the web app in your browser, where you can switch between the three modes (text, image, real-time) from the sidebar.

> **Note:** `real_time.py` currently loads the face-detection and model files using a hardcoded local file path. Update the paths at the top of that file to point to `haarcascade_frontalface_default.xml` and `6-class.keras` in your own project directory before running.

## Project Structure

```
├── app.py                          # Main Streamlit app (mode selector)
├── app_text.py                     # Text-based emotion classifier
├── app_image.py                    # Image-upload facial expression recognition
├── real_time.py                    # Real-time webcam emotion detection
├── Emotion_classifier_svm.ipynb    # SVM training notebook (text model)
├── without-fear.ipynb              # CNN training notebook (facial expression model)
├── svm_model.pkl / tfidf_vectorizer.pkl   # Saved text model + vectorizer
├── 6-class.keras                   # Saved CNN model
├── emotion_dataset_raw.csv         # Text emotion dataset
├── images-6-classes/               # Facial expression image dataset (train/validation)
├── haarcascade_frontalface_default.xml   # OpenCV face detector
└── UI_images/                      # Emotion icons used in the app UI
```

## Dataset

- **Text data**: labeled sentences across 8 emotion categories.
- **Image data**: grayscale 48x48 facial expression images across 6 emotion categories, split into train/validation sets.

## Report

A full write-up covering methodology, evaluation metrics, and confusion matrices for both models is available in [`Text-Based and Real Time Emotion Detection.pdf`](./Text-Based%20and%20Real%20Time%20Emotion%20Detection.pdf).

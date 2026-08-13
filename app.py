# Core Pkgs
import streamlit as st

# Import the separate apps
import app_text
import app_image
import real_time  # Import the real_time app

# Main app function
def main():
    st.sidebar.title("Choose App")
    
    # Allow user to select which app to run
    app_choice = st.sidebar.selectbox(
        "Select App", 
        ["Text-Based Emotion Classifier", "Image-Based Facial Expression Recognition", "Real-Time Emotion Detection"]
    )

    # Execute the corresponding app based on user's choice
    if app_choice == "Text-Based Emotion Classifier":
        app_text.run_app_text()  # Call the function from app_text.py
    elif app_choice == "Image-Based Facial Expression Recognition":
        app_image.run_app_image()  # Call the function from app_image.py
    elif app_choice == "Real-Time Emotion Detection":
        real_time.run_app_real_time()  # Call the function from real_time.py

if __name__ == "__main__":
    main()

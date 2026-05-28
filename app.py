import streamlit as st
import cv2
import numpy as np
from PIL import Image


st.title("Mens Detector 🧑‍🦱")
st.write("පින්තූරයක් අප්ලෝඩ් කරන්න. එහි පුද්ගලයෙකු (මුහුණක්) සිටිනවාදැයි පද්ධතිය විසින් පරීක්ෂා කරනු ඇත.")
uploaded_file = st.file_uploader("පින්තූරය තෝරන්න (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    for (x, y, w, h) in faces:
        cv2.rectangle(img_cv, (x, y), (x+w, y+h), (0, 255, 0), 3)
    img_result = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    st.image(img_result, caption="පරීක්ෂා කළ පින්තූරය", use_column_width=True)
    if len(faces) > 0:
        st.success(f"✅ ඔව්! මෙම පින්තූරයේ පුද්ගලයින් {len(faces)} දෙනෙක් සිටිනවා.")
    else:
        st.error("❌ නැහැ, මෙම පින්තූරයේ කිසිදු පුද්ගලයෙකු හඳුනාගැනීමට නොහැකි වුණා.")
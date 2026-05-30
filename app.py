import streamlit as st
from tensorflow import keras
from PIL import Image
import numpy as np
import pickle

# --------------------------
# Load Model
# --------------------------

model = keras.models.load_model(
    "models/cnn_pet_classifier.h5"
)

class_names = pickle.load(
    open(
        "models/class_names.pkl",
        "rb"
    )
)

# --------------------------
# App Title
# --------------------------

st.title(
    "🐶🐱 Cat vs Dog Classifier"
)

st.write(
    "Upload an image and predict Cat or Dog"
)

IMG_SIZE = (128,128)

# --------------------------
# Preprocessing
# --------------------------

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMG_SIZE
    )

    image = np.array(
        image
    )

    image = image.astype(
        "float32"
    ) / 255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    return image

# --------------------------
# Upload
# --------------------------

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    image = Image.open(
        uploaded_file
    )

    st.image(
        image,
        use_container_width=True
    )

    processed = preprocess_image(
        image
    )

    prediction = model.predict(
        processed
    )

    score = float(
        prediction[0][0]
    )

    st.write(
        f"Raw Score: {score:.4f}"
    )

    # TensorFlow:
    # score near 0 -> class_names[0]
    # score near 1 -> class_names[1]

    if score >= 0.5:

        predicted_class = class_names[1]

        confidence = score * 100

    else:

        predicted_class = class_names[0]

        confidence = (1-score) * 100

    st.success(
        f"Prediction: {predicted_class}"
    )

    st.write(
        f"Confidence: {confidence:.2f}%"
    )
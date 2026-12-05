import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="Aerial Object Classification", page_icon="🛰️", layout="wide"
)

st.title("🛰️ Aerial Object Classification")
st.write("Upload an aerial image to classify it as Bird or Drone.")


@st.cache_resource
def load_classifier():
    candidates = [MODEL_DIR / "mobilenet_best.keras", MODEL_DIR / "cnn_best.keras"]

    model_path = next((p for p in candidates if p.exists()), None)

    if model_path is None:
        return None, None, None

    model = tf.keras.models.load_model(model_path)

    class_path = MODEL_DIR / "class_names.json"

    if not class_path.exists():
        return model, ["bird", "drone"], model_path.name

    class_names = json.loads(class_path.read_text())

    return model, class_names, model_path.name


model, class_names, model_filename = load_classifier()

st.divider()

uploaded = st.file_uploader(
    "Upload an aerial image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded:

    image = Image.open(uploaded).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, caption="Input Image", use_container_width=True)

    with col2:
        st.subheader("Classification Result")

        if model is None:

            st.error("No trained model found. " "Please train a model first.")

            st.code("python -m src.train --model mobilenet --epochs 20")

        else:

            resized = image.resize((224, 224))

            arr = np.asarray(resized, dtype=np.float32)[None, ...]

            probability = float(model.predict(arr, verbose=0).ravel()[0])

            predicted_index = 1 if probability >= 0.5 else 0

            confidence = probability if predicted_index == 1 else 1 - probability

            predicted_label = class_names[predicted_index]

            st.success(f"Prediction: {predicted_label.title()}")

            st.metric("Confidence Score", f"{confidence * 100:.2f}%")

            st.progress(confidence)

            st.write("### Class Probabilities")

            for index, class_name in enumerate(class_names):

                class_probability = probability if index == 1 else 1 - probability

                st.write(
                    f"**{class_name.title()}**: " f"{class_probability * 100:.2f}%"
                )

            st.caption(f"Model Used: {model_filename}")

            st.info(
                "Confidence represents the model's prediction score, "
                "not a guarantee of correctness."
            )

else:

    st.info("Please upload an image to get a prediction.")


import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps, ImageFilter
from pathlib import Path

st.set_page_config(
    page_title="MNIST Digit Intelligence",
    page_icon="🔢",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "models" / "mnist_cnn_best.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# Premium interface styling
st.markdown("""
<style>
.stApp {
    background: #090909;
    color: #f5f5f5;
}
.block-container {
    padding-top: 2rem;
    max-width: 1150px;
}
.hero {
    background: linear-gradient(120deg,#171717,#25200b);
    border: 1px solid #66500b;
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}
.hero h1 {
    color: #ffc928;
    font-size: 38px;
    margin-bottom: 5px;
}
.hero p {
    color: #c7c7c7;
    font-size: 16px;
}
.metric {
    background: #171717;
    border: 1px solid #393939;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
}
.metric h2 {
    color: #ffc928;
    font-size: 32px;
}
.metric p {
    color: #aaa;
    margin: 0;
}
.result {
    background: #191609;
    border: 1px solid #b38b13;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}
.result h1 {
    color: #ffc928;
    font-size: 85px;
    margin: 0;
}
.stButton button {
    background: #ffc928;
    color: #111;
    border: none;
    font-weight: bold;
    border-radius: 9px;
}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🔢 MNIST Digit Intelligence</h1>
    <p>Deep Learning Powered Handwritten Digit Recognition</p>
    <p>Upload a handwritten digit and let the CNN model predict it.</p>
</div>
""", unsafe_allow_html=True)

# Project information
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="metric">
        <h2>99.51%</h2>
        <p>Validation Accuracy</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric">
        <h2>10</h2>
        <p>Digit Classes</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric">
        <h2>CNN</h2>
        <p>Deep Learning Model</p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("📤 Upload Digit Image")
    uploaded = st.file_uploader(
        "Choose a handwritten digit image",
        type=["png", "jpg", "jpeg"]
    )

    st.caption("For best results, upload one clearly written digit.")

    if uploaded:
        image = Image.open(uploaded).convert("L")
        st.image(image, caption="Uploaded image", width=250)

with right:
    st.subheader("🤖 Prediction Result")

    if uploaded:
        try:
            # Convert image to MNIST-like format
            image = Image.open(uploaded).convert("L")
            image.thumbnail((200, 200))

            arr = np.array(image)
            
            # Convert dark digit on light background
            if np.mean(arr) > 127:
                arr = 255 - arr

            # Threshold and crop around digit
            arr = np.where(arr > 40, arr, 0).astype(np.uint8)
            ys, xs = np.where(arr > 0)

            if len(xs) == 0:
                st.warning("No visible digit detected. Please upload another image.")
            else:
                x1, x2 = xs.min(), xs.max() + 1
                y1, y2 = ys.min(), ys.max() + 1

                cropped = Image.fromarray(arr[y1:y2, x1:x2])

                # Fit digit inside 20x20 area
                cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)

                canvas = Image.new("L", (28, 28), 0)
                x = (28 - cropped.width) // 2
                y = (28 - cropped.height) // 2
                canvas.paste(cropped, (x, y))

                processed = np.array(canvas).astype("float32") / 255.0
                processed = processed.reshape(1, 28, 28, 1)

                model = load_model()
                probabilities = model.predict(processed, verbose=0)[0]

                prediction = int(np.argmax(probabilities))
                confidence = float(probabilities[prediction]) * 100

                st.markdown(f"""
                <div class="result">
                    <p style="color:#aaa;">PREDICTED DIGIT</p>
                    <h1>{prediction}</h1>
                    <h3 style="color:#ffc928;">{confidence:.2f}% Confidence</h3>
                </div>
                """, unsafe_allow_html=True)

                st.write("**Class probabilities**")
                for digit, prob in enumerate(probabilities):
                    st.progress(float(prob), text=f"Digit {digit}: {prob*100:.2f}%")

                with st.expander("View processed 28 × 28 image"):
                    st.image(canvas.resize((280, 280)), caption="Model input")

        except Exception as e:
            st.error(f"Prediction error: {e}")
    else:
        st.info("Upload an image to start prediction.")

st.divider()
st.markdown(
    "<p style='text-align:center;color:#888;'>"
    "MNIST Digit Recognition | CNN Deep Learning Project"
    "</p>",
    unsafe_allow_html=True
)

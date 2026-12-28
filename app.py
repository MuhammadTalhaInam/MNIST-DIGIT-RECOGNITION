import streamlit as st
import numpy as np
import tensorflow as tf
import cv2

from PIL import Image
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MNIST Digit Intelligence",
    page_icon="🔢",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mnist_cnn_best.keras"


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )
    return tf.keras.models.load_model(MODEL_PATH)


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(pil_image):

    image = np.array(pil_image.convert("L"))

    h, w = image.shape

    # Resize large images
    scale = min(800 / max(h, w), 1.0)

    if scale < 1:
        image = cv2.resize(
            image,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    # Smooth image
    image = cv2.GaussianBlur(image, (3, 3), 0)

    # Convert dark ink to white foreground
    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove long horizontal notebook lines
    h, w = binary.shape

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(30, int(w * 0.90)), 1)
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    binary = cv2.subtract(binary, horizontal_lines)

    # Remove small noise
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((2, 2), np.uint8)
    )

    # Connected components
    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    if count <= 1:
        raise ValueError(
            "No digit detected. Please upload a clearer image."
        )

    min_area = max(8, int(h * w * 0.0001))

    components = []

    for i in range(1, count):
        x, y, cw, ch, area = stats[i]

        if area >= min_area:
            components.append(i)

    if not components:
        raise ValueError(
            "Could not isolate the handwritten digit."
        )

    # Combine meaningful components
    mask = (
        np.isin(labels, components).astype(np.uint8) * 255
    )

    ys, xs = np.where(mask > 0)

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    cropped = mask[y1:y2, x1:x2]

    # Resize into 20x20 area
    ch, cw = cropped.shape

    scale = 20.0 / max(ch, cw)

    new_w = max(1, int(cw * scale))
    new_h = max(1, int(ch * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Center on 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas


# --------------------------------------------------
# PREMIUM BLACK AND AMBER UI
# --------------------------------------------------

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

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🔢 MNIST Digit Intelligence</h1>
    <p>Deep Learning Powered Handwritten Digit Recognition</p>
    <p>Upload a handwritten digit and let the CNN model predict it.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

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


# --------------------------------------------------
# UPLOAD AND PREDICTION
# --------------------------------------------------

left, right = st.columns([1, 1], gap="large")

with left:

    st.subheader("📤 Upload Digit Image")

    uploaded = st.file_uploader(
        "Choose a handwritten digit image",
        type=["png", "jpg", "jpeg"]
    )

    st.caption(
        "For best results, upload one clearly written digit."
    )

    if uploaded:
        original = Image.open(uploaded).convert("RGB")

        st.image(
            original,
            caption="Uploaded image",
            width=250
        )


with right:

    st.subheader("🤖 Prediction Result")

    if uploaded:

        try:

            processed_image = preprocess_image(original)

            model_input = (
                processed_image.astype("float32") / 255.0
            ).reshape(1, 28, 28, 1)

            model = load_model()

            probabilities = model.predict(
                model_input,
                verbose=0
            )[0]

            prediction = int(np.argmax(probabilities))

            confidence = (
                float(probabilities[prediction]) * 100
            )

            st.markdown(f"""
            <div class="result">
                <p style="color:#aaa;">PREDICTED DIGIT</p>
                <h1>{prediction}</h1>
                <h3 style="color:#ffc928;">
                    {confidence:.2f}% Confidence
                </h3>
            </div>
            """, unsafe_allow_html=True)

            st.write("**Class probabilities**")

            for digit, prob in enumerate(probabilities):

                st.progress(
                    float(prob),
                    text=f"Digit {digit}: {prob * 100:.2f}%"
                )

            with st.expander(
                "View processed 28 × 28 image"
            ):

                st.image(
                    processed_image,
                    caption="MNIST model input",
                    width=280
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    else:
        st.info("Upload an image to start prediction.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <p style='text-align:center;color:#888;'>
    MNIST Digit Recognition | CNN Deep Learning Project
    </p>
    """,
    unsafe_allow_html=True
)

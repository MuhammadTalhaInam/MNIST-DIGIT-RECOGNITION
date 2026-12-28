
import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
from pathlib import Path
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="MNIST Digit Intelligence",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "mnist_cnn_best.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def prepare_digit(binary, target=20):
    binary = (binary > 0).astype(np.uint8) * 255
    ys, xs = np.where(binary > 0)

    if len(xs) == 0:
        raise ValueError("No digit detected. Draw or upload a clear digit.")

    crop = binary[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    scale = target / max(h, w)

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    resized = cv2.resize(
        crop, (nw, nh), interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x0, y0 = (28 - nw)//2, (28 - nh)//2
    canvas[y0:y0+nh, x0:x0+nw] = resized

    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]

        matrix = np.float32([
            [1, 0, round(13.5-cx)],
            [0, 1, round(13.5-cy)]
        ])

        canvas = cv2.warpAffine(
            canvas, matrix, (28, 28),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    return canvas

def preprocess_upload(pil):
    gray = np.array(pil.convert("L"))
    h, w = gray.shape

    scale = min(1000/max(h, w), 1.0)
    if scale < 1:
        gray = cv2.resize(
            gray,
            (int(w*scale), int(h*scale)),
            interpolation=cv2.INTER_AREA
        )

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    h, w = binary.shape
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(30, int(w*0.90)), 1)
    )

    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.subtract(binary, lines)

    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    )

    return prepare_digit(binary)

st.markdown("""
<style>
.stApp {
    background: #090909;
    color: #f5f5f5;
}
.block-container {
    max-width: 1450px;
    padding-top: 0.8rem;
    padding-bottom: 0.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
}
header {visibility: hidden;}
footer {visibility: hidden;}

.hero {
    background: linear-gradient(110deg,#171717,#292109);
    border: 1px solid #80620b;
    border-radius: 13px;
    padding: 12px 20px;
    margin-bottom: 10px;
}
.hero h1 {
    color: #ffc928;
    font-size: 27px;
    margin: 0;
    padding: 0;
}
.hero p {
    color: #c7c7c7;
    margin: 2px 0 0 0;
    font-size: 13px;
}
.stat-strip {
    display: flex;
    justify-content: space-around;
    gap: 8px;
    background: #151515;
    border: 1px solid #333;
    border-radius: 10px;
    padding: 8px;
    margin-bottom: 12px;
}
.stat {
    text-align: center;
    flex: 1;
    font-size: 12px;
    color: #aaa;
}
.stat b {
    display: block;
    color: #ffc928;
    font-size: 18px;
}
.panel {
    background: #141414;
    border: 1px solid #363636;
    border-radius: 13px;
    padding: 12px 14px;
}
.result {
    background: linear-gradient(135deg,#211c0a,#151515);
    border: 1px solid #b38b13;
    border-radius: 14px;
    padding: 12px;
    text-align: center;
}
.result .digit {
    color: #ffc928;
    font-size: 66px;
    font-weight: 800;
    line-height: 1.05;
}
.result .small {
    color: #aaa;
    font-size: 11px;
    letter-spacing: 1px;
}
.result .confidence {
    color: #ffc928;
    font-size: 22px;
    font-weight: 700;
}
.section-title {
    color: #ffc928;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 3px;
}
div.stButton > button {
    border-radius: 9px;
    font-weight: 700;
    min-height: 40px;
}
div[data-testid="stProgressBar"] {
    margin-bottom: 2px;
}
div[data-testid="stProgressBar"] > div {
    height: 7px;
}
div[data-testid="stFileUploader"] {
    padding: 5px;
    border-radius: 10px;
}
.stRadio > div {
    gap: 12px;
}
@media (max-width: 750px) {
    .block-container {
        padding-left: 0.7rem;
        padding-right: 0.7rem;
    }
    .hero h1 {font-size: 21px;}
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🔢 MNIST Digit Intelligence</h1>
    <p>Deep Learning Powered Handwritten Digit Recognition</p>
</div>
<div class="stat-strip">
    <div class="stat"><b>99.51%</b>Validation Accuracy</div>
    <div class="stat"><b>10</b>Digit Classes</div>
    <div class="stat"><b>CNN</b>Deep Learning Model</div>
</div>
""", unsafe_allow_html=True)

# Main horizontal layout
left, right = st.columns([0.95, 1.05], gap="medium")

processed = None
predict_clicked = False

with left:
    st.markdown('<div class="section-title">✍️ INPUT DIGIT</div>',
                unsafe_allow_html=True)

    mode = st.radio(
        "Input method",
        ["Draw a digit", "Upload an image"],
        horizontal=True,
        label_visibility="collapsed"
    )

    if mode == "Draw a digit":
        st.caption("Draw one clear digit in the canvas.")

        drawing = st_canvas(
            fill_color="rgba(0,0,0,0)",
            stroke_width=17,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=250,
            width=250,
            drawing_mode="freedraw",
            key="digit_canvas"
        )

        if drawing.image_data is not None:
            rgba = drawing.image_data.astype(np.uint8)
            gray = cv2.cvtColor(
                rgba[:, :, :3], cv2.COLOR_RGB2GRAY
            )
            _, ink = cv2.threshold(
                gray, 40, 255, cv2.THRESH_BINARY
            )
            try:
                processed = prepare_digit(ink)
            except ValueError:
                processed = None

        predict_clicked = st.button(
            "⚡ Predict Digit",
            type="primary",
            use_container_width=True
        )

        if st.button("Clear Canvas", use_container_width=True):
            st.session_state["clear_canvas_requested"] = True
            st.rerun()

    else:
        uploaded = st.file_uploader(
            "Upload a digit image",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed"
        )

        if uploaded:
            original = Image.open(uploaded).convert("RGB")
            st.image(
                original,
                caption="Uploaded image",
                width=170
            )
            try:
                processed = preprocess_upload(original)
                predict_clicked = True
            except Exception as e:
                st.error(str(e))

    if processed is not None:
        st.caption("Processed model input (28 × 28)")
        st.image(processed, width=95)

with right:
    st.markdown(
        '<div class="section-title">🤖 PREDICTION RESULT</div>',
        unsafe_allow_html=True
    )

    if processed is not None and predict_clicked:
        try:
            x = (
                processed.astype("float32") / 255.0
            ).reshape(1, 28, 28, 1)

            probabilities = load_model().predict(
                x, verbose=0
            )[0]

            prediction = int(np.argmax(probabilities))
            confidence = float(probabilities[prediction]) * 100

            st.markdown(f"""
            <div class="result">
                <div class="small">PREDICTED DIGIT</div>
                <div class="digit">{prediction}</div>
                <div class="confidence">{confidence:.2f}%</div>
                <div class="small">MODEL CONFIDENCE</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**Class probabilities**")

            p1, p2 = st.columns(2, gap="small")
            for digit, prob in enumerate(probabilities):
                col = p1 if digit < 5 else p2
                with col:
                    st.progress(
                        float(prob),
                        text=f"{digit}: {prob*100:.1f}%"
                    )

            if confidence < 60:
                st.warning(
                    "Low confidence. Try drawing a clearer digit."
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    elif mode == "Draw a digit":
        st.info("Draw a digit on the left and click Predict Digit.")
    else:
        st.info("Upload a digit image on the left to get a prediction.")

st.markdown("""
<div style="text-align:center;color:#777;font-size:11px;
margin-top:12px;border-top:1px solid #292929;padding-top:7px;">
MNIST Digit Recognition | CNN Deep Learning Project
</div>
""", unsafe_allow_html=True)

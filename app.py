
import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
from pathlib import Path
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="MNIST Digit Intelligence", page_icon="🔢", layout="wide")
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "mnist_cnn_best.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def prepare_digit(binary, target=20):
    binary = (binary > 0).astype(np.uint8) * 255
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        raise ValueError("No digit detected. Please draw or upload a clear digit.")

    crop = binary[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    scale = target / max(h, w)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x0, y0 = (28-nw)//2, (28-nh)//2
    canvas[y0:y0+nh, x0:x0+nw] = resized

    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"]/m["m00"], m["m01"]/m["m00"]
        matrix = np.float32([[1, 0, round(13.5-cx)],
                             [0, 1, round(13.5-cy)]])
        canvas = cv2.warpAffine(
            canvas, matrix, (28, 28),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
    return canvas

def preprocess_upload(pil):
    gray = np.array(pil.convert("L"))
    h, w = gray.shape
    scale = min(1000/max(h, w), 1.0)
    if scale < 1:
        gray = cv2.resize(gray, (int(w*scale), int(h*scale)),
                          interpolation=cv2.INTER_AREA)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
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
.stApp {background:#090909;color:#f5f5f5}
.block-container {padding-top:2rem;max-width:1150px}
.hero {background:linear-gradient(120deg,#171717,#25200b);
border:1px solid #66500b;padding:28px;border-radius:18px;margin-bottom:22px}
.hero h1 {color:#ffc928;font-size:36px}
.hero p {color:#c7c7c7}
.metric {background:#171717;border:1px solid #393939;
border-radius:14px;padding:18px;text-align:center}
.metric h2 {color:#ffc928;font-size:30px}
.metric p {color:#aaa;margin:0}
.result {background:#191609;border:1px solid #b38b13;
border-radius:18px;padding:22px;text-align:center}
.result h1 {color:#ffc928;font-size:82px;margin:0}
footer {visibility:hidden}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🔢 MNIST Digit Intelligence</h1>
<p>Deep Learning Powered Handwritten Digit Recognition</p>
<p>Draw a digit directly or upload a handwritten image.</p>
</div>
""", unsafe_allow_html=True)

a,b,c = st.columns(3)
for col, value, label in [
    (a,"99.51%","Validation Accuracy"),
    (b,"10","Digit Classes"),
    (c,"CNN","Deep Learning Model")
]:
    with col:
        st.markdown(
            f'<div class="metric"><h2>{value}</h2><p>{label}</p></div>',
            unsafe_allow_html=True
        )

st.divider()
mode = st.radio(
    "Choose input method",
    ["Draw a digit","Upload an image"],
    horizontal=True
)

processed = None
predict_clicked = False

left, right = st.columns([1,1], gap="large")

with left:
    if mode == "Draw a digit":
        st.subheader("✍️ Draw your digit")
        st.caption("Draw one large digit using your mouse or touchscreen.")

        drawing = st_canvas(
            fill_color="rgba(0,0,0,0)",
            stroke_width=18,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=320,
            width=320,
            drawing_mode="freedraw",
            key="digit_canvas"
        )

        predict_clicked = st.button(
            "Predict drawn digit",
            type="primary",
            use_container_width=True
        )

        if drawing.image_data is not None:
            rgba = drawing.image_data.astype(np.uint8)
            gray = cv2.cvtColor(rgba[:,:,:3], cv2.COLOR_RGB2GRAY)
            _, ink = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
            try:
                processed = prepare_digit(ink)
            except ValueError:
                processed = None

        if st.button("Clear drawing"):
            st.rerun()

    else:
        st.subheader("📤 Upload digit image")
        uploaded = st.file_uploader(
            "Choose a handwritten digit",
            type=["png","jpg","jpeg"]
        )
        if uploaded:
            original = Image.open(uploaded).convert("RGB")
            st.image(original, caption="Uploaded image", width=260)
            try:
                processed = preprocess_upload(original)
                predict_clicked = True
            except Exception as e:
                st.error(str(e))

with right:
    st.subheader("🤖 Prediction result")

    if processed is not None and predict_clicked:
        try:
            st.image(processed, caption="Processed 28 × 28 model input", width=220)

            x = (processed.astype("float32")/255.0).reshape(1,28,28,1)
            probabilities = load_model().predict(x, verbose=0)[0]

            prediction = int(np.argmax(probabilities))
            confidence = float(probabilities[prediction])*100

            st.markdown(f"""
            <div class="result">
            <p style="color:#aaa">PREDICTED DIGIT</p>
            <h1>{prediction}</h1>
            <h3 style="color:#ffc928">{confidence:.2f}% Confidence</h3>
            </div>
            """, unsafe_allow_html=True)

            st.write("**Class probabilities**")
            for digit, prob in enumerate(probabilities):
                st.progress(float(prob),
                    text=f"Digit {digit}: {prob*100:.2f}%")

            if confidence < 60:
                st.warning("Low confidence. Try a clearer or larger digit.")

        except Exception as e:
            st.error(f"Prediction error: {e}")

    elif mode == "Draw a digit":
        st.info("Draw a digit and click Predict drawn digit.")
    else:
        st.info("Upload an image to start prediction.")

st.divider()
st.markdown(
    "<p style='text-align:center;color:#888'>MNIST Digit Recognition | CNN Deep Learning Project</p>",
    unsafe_allow_html=True
)

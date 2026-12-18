
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from segmentation import segment_digits

st.set_page_config(
    page_title="Arabic Digit AI",
    page_icon="🔢",
    layout="wide"
)

# Custom Design
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1120, #111c32);
    color: #ffffff;
}
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}
h1, h2, h3, p, label {
    color: #f1f5f9 !important;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #38bdf8;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 16px;
}
.result-box {
    background: #17243a;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
}
.result-number {
    color: #38bdf8;
    font-size: 42px;
    font-weight: bold;
}
div[data-testid="stMetric"] {
    background: #17243a;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #334155;
}
.stButton button {
    background: #0284c7;
    color: white;
    border: none;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

MODEL_FILES = {
    "Custom CNN": "cnn_digits_phase3.keras",
    "Transfer Learning (MobileNetV2)": "arabic_digits_transfer_learning.keras",
}

@st.cache_resource
def get_model(model_name):
    return load_model(MODEL_FILES[model_name], compile=False)

# Header
st.markdown(
    '<div class="main-title">Arabic Digit AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Handwritten Arabic Digit Recognition System</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

st.markdown("### Upload Your Image")
st.write("Upload an image containing handwritten digits to recognize them.")

model_name = st.selectbox("Choose the model", list(MODEL_FILES.keys()))

uploaded = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "bmp"]
)

if uploaded is not None:
    pil_image = Image.open(uploaded).convert("RGB")
    image_rgb = np.array(pil_image)

    st.image(
        image_rgb,
        caption="Uploaded Image",
        use_container_width=True
    )

    with st.spinner("AI is recognizing your digits..."):
        try:
            result = segment_digits(image_rgb)
            model = get_model(model_name)

            batch = np.stack(result["digits"], axis=0)
            batch = batch[..., np.newaxis].astype("float32")

            probabilities = model.predict(batch, verbose=0)
            predictions = np.argmax(probabilities, axis=1)
            confidences = np.max(probabilities, axis=1)

        except Exception as exc:
            st.error(f"Could not process this image: {exc}")
            st.stop()

    # Draw detected boxes
    boxed = image_rgb.copy()

    for index, (x, y, w, h) in enumerate(
        result["boxes"], start=1
    ):
        cv2.rectangle(
            boxed, (x, y), (x + w, y + h),
            (0, 180, 0), 2
        )
        cv2.putText(
            boxed, str(index),
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 120, 0), 2
        )

    st.divider()
    st.markdown("### Detection Results")
    st.image(
        boxed,
        caption="Detected Digits",
        use_container_width=True
    )

    st.image(
        result["binary"],
        caption="Processed Image (thresholded + denoised)",
        use_container_width=True
    )

    st.markdown("### Individual Predictions")

    cols = st.columns(min(5, len(predictions)))

    for i, (digit_img, prediction, confidence) in enumerate(
        zip(result["digits"], predictions, confidences)
    ):
        with cols[i % len(cols)]:
            st.image(
                digit_img,
                caption=f"Crop {i+1}",
                clamp=True,
                width=100
            )
            st.metric(
                f"Digit {i+1}",
                str(int(prediction)),
                f"{confidence * 100:.1f}% confidence"
            )

    # Final Result
    final_text = "".join(
        str(int(x)) for x in predictions
    )

    st.divider()
    st.markdown("### Final Recognition")

    st.markdown(
        f"""
        <div class="result-box">
            <div style="color:#94a3b8;font-size:16px;">
                Recognized Sequence
            </div>
            <div class="result-number">{final_text}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if result["rows"] > 1:
        st.info(
            "Multiple rows detected. Reading order: "
            "top to bottom, then left to right."
        )

    st.caption(
        "Each connected component is treated as one digit. "
        "Clear spacing between digits is recommended."
    )

else:
    st.info("Upload an image to start digit recognition.")

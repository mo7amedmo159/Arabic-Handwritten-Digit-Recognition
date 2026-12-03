import streamlit as st
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from segmentation import segment_digits

st.set_page_config(page_title="Arabic Handwritten Digit Recognition", page_icon="🔢", layout="wide")

@st.cache_resource
def get_model():
    return load_model("cnn_digits_phase3.keras", compile=False)

st.title("Arabic Handwritten Digit Recognition")
st.write("Upload an image containing handwritten digits. The application detects each digit and predicts it using the trained CNN model.")

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded is not None:
    pil_image = Image.open(uploaded).convert("RGB")
    image_rgb = np.array(pil_image)
    st.image(image_rgb, caption="Uploaded image", use_container_width=True)

    with st.spinner("Detecting and recognizing digits..."):
        try:
            result = segment_digits(image_rgb)
            model = get_model()
            batch = np.stack(result["digits"], axis=0)[..., np.newaxis].astype("float32")
            probabilities = model.predict(batch, verbose=0)
            predictions = np.argmax(probabilities, axis=1)
            confidences = np.max(probabilities, axis=1)
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")
            st.stop()

    # Draw detected component boxes in reading order.
    boxed = image_rgb.copy()
    for index, (x, y, w, h) in enumerate(result["boxes"], start=1):
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 180, 0), 2)
        cv2.putText(boxed, str(index), (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 120, 0), 2)

    st.subheader("Detected digits")
    st.image(boxed, caption="Detected components in reading order", use_container_width=True)

    cols = st.columns(min(5, len(predictions)))
    for i, (digit_img, prediction, confidence) in enumerate(zip(result["digits"], predictions, confidences)):
        with cols[i % len(cols)]:
            st.image(digit_img, caption=f"Crop {i+1}", clamp=True, width=100)
            st.metric(f"Digit {i+1}", str(int(prediction)), f"{confidence * 100:.1f}% confidence")

    final_text = "".join(str(int(x)) for x in predictions)
    st.success(f"Recognized sequence: {final_text}")
    if result["rows"] > 1:
        st.info("The image contains multiple rows. The sequence is read from top to bottom, and left to right within each row.")
    st.caption("Note: each connected component is treated as one digit. Touching digits or digits written in disconnected strokes may need clearer spacing or manual correction.")

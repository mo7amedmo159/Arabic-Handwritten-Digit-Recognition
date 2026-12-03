# Arabic Handwritten Digit Recognition

A Streamlit application that detects handwritten digit components in an uploaded image and classifies each component with a trained CNN.

## Files
- `app.py`: Streamlit user interface and model inference.
- `segmentation.py`: image thresholding, component detection, row ordering, cropping, and 28x28 normalization.
- `cnn_digits_phase3.keras`: trained CNN model.
- `requirements.txt`: Python dependencies.

## Run locally (Windows / VS Code)

1. Install Python 3.10 or 3.11 (recommended for TensorFlow compatibility).
2. Open this folder in VS Code.
3. Open Terminal and create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate it:

   ```bash
   venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Start the application:

   ```bash
   streamlit run app.py
   ```

7. The application opens in your browser. Upload a clear photo or scan of handwritten digits.

## Input expectations
- Dark handwritten digits on a light background.
- Leave visible space between separate digits.
- For multiple rows, the reading order is top-to-bottom, then left-to-right.
- Each connected component is treated as one digit. Touching digits or disconnected parts of a digit may need manual correction.

## Model input
The CNN receives grayscale images with shape `28x28x1`, normalized to `[0, 1]`, with white strokes on a black background. The segmentation preprocessing uses the same polarity.

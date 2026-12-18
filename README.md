# Arabic-Indic Handwritten Number Recognition

A system that reads a handwritten multi-digit Arabic-Indic number from an image: it thresholds the image, finds each digit with OpenCV, classifies each digit with a deep-learning model, and joins the predictions into one number. Two models are included and compared: a Custom CNN and a MobileNetV2 Transfer Learning model.

## Dataset
- **Source:** MADBase (Arabic handwritten digits), loaded from HuggingFace: `MagedSaeed/MADBase`.
- **Additional samples:** the prepared file contains 39 extra handwritten samples on top of MADBase (train set: 42,039 images, validation: 9,000, test: 9,000). `[TEAM: describe who wrote them, how they were scanned/cropped and labeled]`
- **Split:** 70% train / 15% validation / 15% test, stratified, `random_state=42`. The test set is kept separate.
- **File:** `data/arabic_digits_prepared_with_handwriting.npz` (keys: `X_train, y_train, X_val, y_val, X_test, y_test`; images 28x28, values 0-1, white digit on black background).

## Files
- `app.py`: Streamlit app (upload an image, choose the model, see processed image, crops, predictions, final number).
- `segmentation.py`: grayscale, Otsu threshold, denoising, contour detection, row/left-to-right ordering, cropping, 28x28 normalization.
- `compare.py`: compares both models and writes `comparison_results.md`.
- `cnn_digits_phase3.keras`: Custom CNN trained with data augmentation (test accuracy 99.52%).
- `arabic_digits_transfer_learning.keras`: MobileNetV2 Transfer Learning model (test accuracy 99.46%).
- `models_archive/`: other CNN training runs kept for reference (`cnn_digits_best`, `cnn_digits_phase3_1`, `cnn_digits_phase3_1_1`).
- `notebooks/`: phase 2 (data and segmentation), phase 3 (CNN training), phase 4 (Transfer Learning training), run in Google Colab.
- `comparison_results.md`: comparison table (accuracy, loss, size, inference time, full-number accuracy).

## Install and run
1. Python 3.10 or 3.11.
2. `python -m venv venv` then activate it (`venv\Scripts\activate` on Windows).
3. `pip install -r requirements.txt`
4. `streamlit run app.py`
5. Upload a clear photo/scan of dark handwritten digits on a light background, and choose the model in the dropdown.

## Reproduce the experiments
- Data preparation and segmentation: `notebooks/Untitled52_phase2_fixed.ipynb` (Colab).
- Custom CNN: `notebooks/phase3_cnn_from_scratch.ipynb` (Colab, upload the `.npz` when asked).
- Transfer Learning: `notebooks/phase4_transfer_learning_mobilenetv2.ipynb` (Colab, upload the `.npz` when asked).
- Comparison: run `python compare.py` from this folder.
- Note: retraining gives slightly different results because training involves randomness.

## Input expectations
- Dark writing on a light background; leave space between digits.
- Multiple rows are read top to bottom, then left to right.
- Each connected component is treated as one digit.

## Model input
Both saved models take 28x28x1 images in the range 0-1 (white digit on black). The Transfer Learning model resizes to 96x96 and converts to 3 channels inside the model.

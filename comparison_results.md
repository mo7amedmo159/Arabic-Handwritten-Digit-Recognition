# Model comparison (same test set, same pipeline)

| Metric | Custom CNN | Transfer Learning (MobileNetV2) |
|---|---|---|
| Test accuracy, single digits (9000 images) % | 99.52 | 99.46 |
| Test loss | 0.0180 | 0.0205 |
| Model file size (MB) | 2.06 | 9.78 |
| Parameters | 167,114 | 2,270,794 |
| Single digit via segmentation, binary crops (current app) % | 99.7 | 47.7 |
| Single digit via segmentation, grayscale crops % | 99.7 | 98.7 |
| Inference time per digit (ms) | 4.84 | 77.93 |
| Full pipeline time per 5-digit number (ms) | 6.0 | 103.2 |
| Full-number accuracy, clean (150 numbers) % | 68.7 | 0.0 |
| Full-number accuracy, tilted 8 degrees % | 0.0 | 0.0 |
| Full-number accuracy, added noise % | 64.0 | 3.3 |

Notes:
- Full numbers are synthetic: random digits from the TEST set placed side by side on a page, then passed through `segment_digits` (same pipeline for both models).
- Both models were run on identical images. The segmentation step outputs binarized (black/white) crops; the Transfer Learning model is much less accurate on those than on grayscale crops, while the Custom CNN (trained with augmentation) performs the same on both.
- Training time and training/validation curves come from the Colab notebooks (not computed here).
- Real handwriting photos were not included in this script.
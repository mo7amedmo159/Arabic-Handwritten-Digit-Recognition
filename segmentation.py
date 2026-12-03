import cv2
import numpy as np


def _group_and_order_boxes(boxes):
    """Group detected boxes into text rows, then order left-to-right."""
    items = []
    for x, y, w, h in boxes:
        items.append({
            "box": (x, y, w, h),
            "cx": x + w / 2.0,
            "cy": y + h / 2.0,
            "h": h,
        })

    items.sort(key=lambda item: item["cy"])
    rows = []

    for item in items:
        best_row = None
        best_distance = float("inf")

        for row in rows:
            row_center = float(np.median([entry["cy"] for entry in row]))
            row_height = float(np.median([entry["h"] for entry in row]))
            tolerance = max(12, 0.6 * max(item["h"], row_height))
            distance = abs(item["cy"] - row_center)
            if distance <= tolerance and distance < best_distance:
                best_row = row
                best_distance = distance

        if best_row is None:
            rows.append([item])
        else:
            best_row.append(item)

    ordered = []
    for row in rows:
        row.sort(key=lambda item: item["cx"])
        ordered.extend(item["box"] for item in row)

    return ordered, len(rows)


def _normalize_crop(crop):
    """Convert a white digit on black background to the CNN's 28x28 input."""
    h, w = crop.shape
    if h == 0 or w == 0:
        raise ValueError("An empty digit crop was detected.")

    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas.astype(np.float32) / 255.0


def segment_digits(image_rgb):
    """
    Segment a photo/scan into connected digit components.
    Returns normalized 28x28 images and their bounding boxes in reading order.
    """
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("The uploaded image is empty.")

    if image_rgb.ndim == 2:
        gray = image_rgb
    else:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((2, 2), np.uint8)
    clean_binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        clean_binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    image_h, image_w = clean_binary.shape
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area >= 8 and w >= 2 and h >= 2:
            if w < image_w * 0.95 and h < image_h * 0.95:
                boxes.append((x, y, w, h))

    if not boxes:
        raise ValueError(
            "No digit components were detected. Use a clear image with dark writing on a light background."
        )

    ordered_boxes, row_count = _group_and_order_boxes(boxes)
    digits = []
    for x, y, w, h in ordered_boxes:
        crop = clean_binary[y:y + h, x:x + w]
        digits.append(_normalize_crop(crop))

    return {
        "digits": digits,
        "boxes": ordered_boxes,
        "rows": row_count,
        "binary": clean_binary,
    }

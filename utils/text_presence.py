import cv2
import numpy as np
import easyocr

from pathlib import Path
from threading import Lock


# ======================================
# DETECTOR CONFIGURATION
# ======================================

GPU = False

_reader = None
_reader_lock = Lock()


# ======================================
# INITIALIZE TEXT DETECTOR
# ======================================

def get_text_detector():

    global _reader

    with _reader_lock:

        if _reader is None:

            print("\nInitializing text presence detector...")

            _reader = easyocr.Reader(
                ['en'],
                gpu=GPU,
                detector=True,
                recognizer=False
            )

            print("Text presence detector initialized.")

    return _reader


# ======================================
# LOAD IMAGE
# ======================================

def load_detection_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    return image


# ======================================
# DETECT TEXT PRESENCE
# ======================================

def detect_text_presence(image_path):

    image = load_detection_image(image_path)

    reader = get_text_detector()

    with _reader_lock:

        horizontal, free = reader.detect(image)

    horizontal_count = len(horizontal[0])
    free_count = len(free[0])

    total_boxes = horizontal_count + free_count

    text_exists = total_boxes > 0

    return {
        "image": Path(image_path).name,
        "text_exists": text_exists,
        "action": "PROCESS" if text_exists else "SKIP",
        "detected_boxes": total_boxes,
        "horizontal_boxes": horizontal_count,
        "free_boxes": free_count
    }


# ======================================
# BOOLEAN TEXT PRESENCE
# ======================================

def has_text(image_path):

    result = detect_text_presence(image_path)

    return result["text_exists"]
"""Existing adaptive padding and upscaling."""
import cv2
import numpy as np
import json
from pathlib import Path
from .segmentation import load_image, analyze_image, create_binary_mask

ENABLE_PADDING = True
ENABLE_UPSCALING = True
TARGET_MAX_ASPECT_RATIO = 4.0
TARGET_CHARACTER_HEIGHT = 24
MAX_UPSCALE = 3.0
MAX_PREPARED_SIDE = 2400


def prepare_ocr_image(segment_path, prepared_dir):
    segment_path = Path(segment_path)
    prepared_dir = Path(prepared_dir)
    image = load_image(segment_path)
    height, width = image.shape[:2]
    analysis = analyze_image(create_binary_mask(image))
    char_height = analysis["character_height"]
    scale = 1.0
    if ENABLE_UPSCALING and analysis["component_count"] >= 3:
        scale = max(1.0, min(MAX_UPSCALE,
                            TARGET_CHARACTER_HEIGHT / max(1, char_height),
                            MAX_PREPARED_SIDE / max(height, width)))
    if scale > 1.01:
        image = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_CUBIC)
    else:
        scale = 1.0
    h, w = image.shape[:2]
    top = bottom = left = right = 0
    if ENABLE_PADDING:
        # Estimate background from the crop perimeter, not a fixed color.
        edges = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
        background = tuple(int(v) for v in np.median(edges, axis=0))
        # Add context only for unusually thin/wide crops or small crops.
        if max(w / h, h / w) > TARGET_MAX_ASPECT_RATIO or min(h, w) < 4 * char_height * scale:
            margin = max(2, round(char_height * scale * 0.5))
            extra_h = max(2 * margin, int(np.ceil(w / TARGET_MAX_ASPECT_RATIO)) - h)
            extra_w = max(2 * margin, int(np.ceil(h / TARGET_MAX_ASPECT_RATIO)) - w)
            top, bottom = extra_h // 2, extra_h - extra_h // 2
            left, right = extra_w // 2, extra_w - extra_w // 2
            image = cv2.copyMakeBorder(image, top, bottom, left, right,
                                       cv2.BORDER_CONSTANT, value=background)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    target = prepared_dir / segment_path.name
    if not cv2.imwrite(str(target), image):
        raise IOError(f"Unable to save prepared image: {target}")
    info = {"original_size": [width, height],
            "prepared_size": [image.shape[1], image.shape[0]],
            "estimated_character_height": char_height,
            "scale": round(scale, 3),
            "padding": {"top": top, "bottom": bottom, "left": left, "right": right}}
    print("OCR preparation:", json.dumps(info))
    return target, info

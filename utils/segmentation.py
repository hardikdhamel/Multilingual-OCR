"""Existing XY-cut segmentation and original crop export."""
import cv2
import numpy as np
import json
from pathlib import Path
from config import ENABLE_LAYOUT_SEGMENTATION
from layout_modules.layout_segmentation import (
    segment_layout
)

MAX_DEPTH = 8
MAX_SEGMENTS = 32
READING_DIRECTION = "ltr"


def load_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    return image


def create_binary_mask(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    height, width = gray.shape

    # Automatically determine thresholding
    # window size from image dimensions.

    block_size = max(
        3,
        int(min(height, width) * 0.05)
    )

    if block_size % 2 == 0:
        block_size += 1

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        10
    )

    # Handle predominantly dark backgrounds

    if np.mean(binary > 0) > 0.5:
        binary = cv2.bitwise_not(binary)

    return binary


def analyze_image(binary):

    height, width = binary.shape

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    character_widths = []
    character_heights = []

    for x, y, w, h, area in stats[1:]:

        if (
            area >= 5
            and 3 <= h <= height * 0.20
            and 2 <= w <= width * 0.20
            and 0.1 <= w / max(h, 1) <= 6
        ):

            character_widths.append(w)
            character_heights.append(h)

    char_height = (
        int(np.median(character_heights))
        if character_heights
        else max(4, int(height * 0.02))
    )

    char_width = (
        int(np.median(character_widths))
        if character_widths
        else max(3, int(char_height * 0.6))
    )

    return {
        "width": width,
        "height": height,
        "character_height": max(3, char_height),
        "character_width": max(2, char_width),
        "foreground_density": float(
            np.mean(binary > 0)
        ),
        "component_count": len(character_heights)
    }


def detect_separator_lines(binary, analysis):

    height, width = binary.shape

    char_height = analysis["character_height"]
    char_width = analysis["character_width"]

    horizontal_length = min(
        width,
        max(
            char_width * 15,
            int(width * 0.25)
        )
    )

    vertical_length = min(
        height,
        max(
            char_height * 8,
            int(height * 0.25)
        )
    )

    horizontal_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (horizontal_length, 1)
        )
    )

    vertical_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, vertical_length)
        )
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    vertical_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel
    )

    return horizontal_lines, vertical_lines


def create_text_line_mask(binary, analysis):

    char_width = analysis["character_width"]
    char_height = analysis["character_height"]

    kernel_width = max(
        3,
        int(char_width * 1.5)
    )

    kernel_height = max(
        1,
        int(char_height * 0.15)
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, kernel_height)
    )

    text_mask = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    return text_mask


def find_gaps(projection, threshold):

    gaps = []

    start = None

    for index, value in enumerate(projection):

        if value <= threshold:

            if start is None:
                start = index

        elif start is not None:

            gaps.append((start, index))
            start = None

    if start is not None:
        gaps.append((start, len(projection)))

    return gaps


def calculate_gap_threshold(projection):

    projection = np.asarray(
        projection,
        dtype=np.float32
    )

    positive = projection[projection > 0]

    if positive.size == 0:
        return 0.0

    low_density = float(
        np.percentile(projection, 10)
    )

    typical_density = float(
        np.median(positive)
    )

    return min(
        low_density + typical_density * 0.05,
        typical_density * 0.20
    )


def has_content(region):

    return (
        region.size > 0
        and np.count_nonzero(region) > 0
    )


def find_best_cut(binary, analysis):

    height, width = binary.shape

    char_height = analysis["character_height"]
    char_width = analysis["character_width"]

    # Minimum region dimensions depend
    # on estimated character dimensions.

    min_width = max(3, char_width * 5)

    min_height = max(3, char_height * 2)

    # Detect document separator lines.

    horizontal_lines, vertical_lines = (
        detect_separator_lines(
            binary,
            analysis
        )
    )

    separator_mask = cv2.bitwise_or(
        horizontal_lines,
        vertical_lines
    )

    # Remove separators from layout mask only.

    clean_mask = cv2.bitwise_and(
        binary,
        cv2.bitwise_not(separator_mask)
    )

    text_mask = create_text_line_mask(
        clean_mask,
        analysis
    )

    horizontal_projection = np.mean(
        text_mask > 0,
        axis=1
    )

    vertical_projection = np.mean(
        text_mask > 0,
        axis=0
    )

    horizontal_threshold = (
        calculate_gap_threshold(
            horizontal_projection
        )
    )

    vertical_threshold = (
        calculate_gap_threshold(
            vertical_projection
        )
    )

    horizontal_gaps = find_gaps(
        horizontal_projection,
        horizontal_threshold
    )

    vertical_gaps = find_gaps(
        vertical_projection,
        vertical_threshold
    )

    # Estimate meaningful gap sizes
    # using the current region.

    horizontal_sizes = [
        end - start
        for start, end in horizontal_gaps
        if start > 0 and end < height
    ]

    vertical_sizes = [
        end - start
        for start, end in vertical_gaps
        if start > 0 and end < width
    ]

    typical_horizontal_gap = (
        float(np.median(horizontal_sizes))
        if horizontal_sizes
        else char_height * 0.5
    )

    typical_vertical_gap = (
        float(np.median(vertical_sizes))
        if vertical_sizes
        else char_width * 0.5
    )

    min_horizontal_gap = max(
        2,
        char_height * 0.65,
        typical_horizontal_gap * 1.6
    )

    min_vertical_gap = max(
        2,
        char_width * 0.65,
        typical_vertical_gap * 1.4
    )

    # Identify foreground components
    # for boundary safety validation.

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            clean_mask,
            connectivity=8
        )
    )

    components = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, area in stats[1:]
        if area >= 3
    ]

    def is_safe_cut(axis, position):

        for x, y, w, h in components:

            if axis == "horizontal":

                if y < position < y + h:
                    return False

            else:

                if x < position < x + w:
                    return False

        return True

    candidates = []

    def add_candidate(
        axis,
        position,
        score,
        source
    ):

        position = int(position)

        if axis == "horizontal":

            if (
                position < min_height
                or height - position < min_height
            ):
                return

            first = clean_mask[:position, :]
            second = clean_mask[position:, :]

        else:

            if (
                position < min_width
                or width - position < min_width
            ):
                return

            first = clean_mask[:, :position]
            second = clean_mask[:, position:]

        if not has_content(first):
            return

        if not has_content(second):
            return

        if not is_safe_cut(axis, position):
            return

        candidates.append({
            "axis": axis,
            "position": position,
            "score": float(score),
            "source": source
        })

    # Horizontal whitespace boundaries

    for start, end in horizontal_gaps:

        gap_size = end - start

        if gap_size < min_horizontal_gap:
            continue

        position = (start + end) // 2

        add_candidate(
            "horizontal",
            position,
            gap_size / min_horizontal_gap,
            "adaptive_horizontal_gap"
        )

    # Vertical whitespace boundaries

    for start, end in vertical_gaps:

        gap_size = end - start

        if gap_size < min_vertical_gap:
            continue

        position = (start + end) // 2

        add_candidate(
            "vertical",
            position,
            gap_size / min_vertical_gap,
            "adaptive_vertical_gap"
        )

    # Separator line coverage

    horizontal_coverage = np.mean(
        horizontal_lines > 0,
        axis=1
    )

    vertical_coverage = np.mean(
        vertical_lines > 0,
        axis=0
    )

    def separator_threshold(coverage):

        maximum = float(np.max(coverage))

        return max(
            0.45,
            maximum * 0.85
        )

    horizontal_separator_threshold = (
        separator_threshold(
            horizontal_coverage
        )
    )

    vertical_separator_threshold = (
        separator_threshold(
            vertical_coverage
        )
    )

    # Horizontal separator candidates

    for position in np.where(
        horizontal_coverage
        >= horizontal_separator_threshold
    )[0]:

        add_candidate(
            "horizontal",
            position,
            2.0 + horizontal_coverage[position],
            "horizontal_separator"
        )

    # Vertical separator candidates

    for position in np.where(
        vertical_coverage
        >= vertical_separator_threshold
    )[0]:

        add_candidate(
            "vertical",
            position,
            2.0 + vertical_coverage[position],
            "vertical_separator"
        )

    print(f"\nRegion: {width} x {height}")

    print(
        "Character size:",
        f"{char_width} x {char_height}"
    )

    print(
        "Adaptive horizontal gap:",
        round(min_horizontal_gap, 2)
    )

    print(
        "Adaptive vertical gap:",
        round(min_vertical_gap, 2)
    )

    print(
        "Horizontal gaps:",
        len(horizontal_gaps)
    )

    print(
        "Vertical gaps:",
        len(vertical_gaps)
    )

    print(
        "Valid candidates:",
        len(candidates)
    )

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda item: item["score"]
    )


def recursive_xy_cut(
    binary,
    bbox,
    depth=0,
    budget=MAX_SEGMENTS
):

    x1, y1, x2, y2 = bbox

    region = binary[y1:y2, x1:x2]

    if (
        region.size == 0
        or depth >= MAX_DEPTH
        or budget <= 1
    ):
        return [bbox]

    # Recalculate characteristics for
    # every individual region.

    analysis = analyze_image(region)

    if analysis["component_count"] < 3:
        return [bbox]

    best_cut = find_best_cut(
        region,
        analysis
    )

    if best_cut is None:
        return [bbox]

    position = best_cut["position"]

    if best_cut["axis"] == "horizontal":

        cut_y = y1 + position

        first_bbox = (
            x1, y1, x2, cut_y
        )

        second_bbox = (
            x1, cut_y, x2, y2
        )

    else:

        cut_x = x1 + position

        first_bbox = (
            x1, y1, cut_x, y2
        )

        second_bbox = (
            cut_x, y1, x2, y2
        )

        if READING_DIRECTION == "rtl":

            first_bbox, second_bbox = (
                second_bbox,
                first_bbox
            )

    print(
        f"Depth {depth}: "
        f"{best_cut['axis']} cut | "
        f"Position: {position} | "
        f"Source: {best_cut['source']}"
    )

    first_regions = recursive_xy_cut(
        binary,
        first_bbox,
        depth + 1,
        budget - 1
    )

    remaining_budget = (
        budget - len(first_regions)
    )

    second_regions = recursive_xy_cut(
        binary,
        second_bbox,
        depth + 1,
        remaining_budget
    )

    return first_regions + second_regions


def segment_image(image):

    height, width = image.shape[:2]

    binary = create_binary_mask(image)

    analysis = analyze_image(binary)

    print("\nImage analysis:")

    print(
        json.dumps(
            analysis,
            indent=4
        )
    )

    regions = recursive_xy_cut(
        binary,
        (0, 0, width, height)
    )

    return regions, analysis


def save_segments(
    image,
    regions,
    image_path,
    analysis,
    output_dir
):

    image_path = Path(image_path)
    image_output_dir = Path(output_dir)

    image_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    segments = []

    for index, bbox in enumerate(
        regions,
        start=1
    ):

        x1, y1, x2, y2 = bbox

        # Crop original image.
        # No thresholding or enhancement
        # is applied to the saved image.

        crop = image[y1:y2, x1:x2].copy()

        filename = f"segment_{index:03d}.png"

        segment_path = (
            image_output_dir / filename
        )

        success = cv2.imwrite(
            str(segment_path),
            crop
        )

        if not success:
            raise IOError(
                f"Unable to save: {segment_path}"
            )

        segments.append({
            "id": index,
            "filename": filename,
            "bbox": [
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            ],
            "width": int(x2 - x1),
            "height": int(y2 - y1),
            "reading_order": index
        })

        print("\n" + "-" * 50)

        print("Segment:", index)

        print("Bounding box:", bbox)

        print(
            "Dimensions:",
            f"{x2 - x1} x {y2 - y1}"
        )

        print("Saved:", segment_path)

    metadata = {
        "image": image_path.name,
        "original_width": image.shape[1],
        "original_height": image.shape[0],
        "total_segments": len(segments),
        "reading_direction": READING_DIRECTION,
        "image_analysis": analysis,
        "segments": segments
    }

    metadata_path = (
        image_output_dir / "segmentation.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    return image_output_dir


# ==========================================
# SEGMENTATION ROUTER
# ==========================================

def generate_segments(
    image,
    image_path,
    output_dir
):

    image_path = Path(image_path)
    output_dir = Path(output_dir)

    segments_dir = output_dir / "segments"

    segments_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ======================================
    # NEW LAYOUT SEGMENTATION
    # ======================================

    if ENABLE_LAYOUT_SEGMENTATION:

        print("\n" + "=" * 55)
        print("LAYOUT-AWARE SEGMENTATION")
        print("=" * 55)

        metadata = segment_layout(
            image=image,
            image_path=image_path,
            segments_dir=segments_dir
        )

        print(
            "Total segments:",
            metadata["total_segments"]
        )

        return segments_dir

    # ======================================
    # PREVIOUS SEGMENTATION
    # ======================================

    print("\n" + "=" * 55)
    print("PREVIOUS SEGMENTATION METHOD")
    print("=" * 55)

    regions, analysis = segment_image(image)

    segments_dir = save_segments(
        image,
        regions,
        image_path,
        analysis,
        segments_dir
    )

    return segments_dir
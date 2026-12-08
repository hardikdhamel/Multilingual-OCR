"""Layout detection."""

import numpy as np
from utils.text_presence import get_text_detector

MIN_GUTTER_WIDTH_FACTOR = 0.35
MAX_COLUMN_OCCUPANCY = 0.05
MIN_COLUMN_WIDTH_RATIO = 0.12
SPANNING_BOX_WIDTH_RATIO = 0.65
MIN_COLUMN_TEXT_BOXES = 4
MIN_BODY_VERTICAL_COVERAGE = 0.30

def create_box(bbox, box_id, box_type):

    x1, y1, x2, y2 = map(int, bbox)

    return {
        "id": box_id,
        "type": box_type,
        "bbox": [x1, y1, x2, y2],
        "width": x2 - x1,
        "height": y2 - y1,
        "center_x": (x1 + x2) / 2,
        "center_y": (y1 + y2) / 2
    }


def detect_text_boxes(image):

    reader = get_text_detector()

    horizontal, free = reader.detect(image)

    image_height, image_width = image.shape[:2]

    boxes = []

    def add_box(bbox, box_type):

        x1, y1, x2, y2 = map(int, bbox)

        x1 = max(0, min(image_width, x1))
        x2 = max(0, min(image_width, x2))

        y1 = max(0, min(image_height, y1))
        y2 = max(0, min(image_height, y2))

        if x2 <= x1 or y2 <= y1:

            return

        boxes.append(
            create_box(
                [x1, y1, x2, y2],
                len(boxes) + 1,
                box_type
            )
        )

    for box in horizontal[0]:

        x1, x2, y1, y2 = map(int, box)

        add_box(
            [x1, y1, x2, y2],
            "horizontal"
        )

    for polygon in free[0]:

        points = np.asarray(
            polygon,
            dtype=np.float32
        )

        x1, y1 = np.floor(
            points.min(axis=0)
        ).astype(int)

        x2, y2 = np.ceil(
            points.max(axis=0)
        ).astype(int)

        add_box(
            [x1, y1, x2, y2],
            "free"
        )

    return boxes


def analyze_text_boxes(boxes):

    if not boxes:

        return {
            "total_boxes": 0,
            "median_height": 0,
            "median_width": 0
        }

    heights = [
        box["height"]
        for box in boxes
    ]

    widths = [
        box["width"]
        for box in boxes
    ]

    return {
        "total_boxes": len(boxes),

        "median_height": float(
            np.median(heights)
        ),

        "median_width": float(
            np.median(widths)
        ),

        "mean_height": float(
            np.mean(heights)
        ),

        "minimum_height": min(heights),

        "maximum_height": max(heights),

        "minimum_width": min(widths),

        "maximum_width": max(widths)
    }


def create_occupancy_mask(image, boxes):

    height, width = image.shape[:2]

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for box in boxes:

        x1, y1, x2, y2 = box["bbox"]

        mask[y1:y2, x1:x2] = 255

    return mask


def detect_column_gutters(image, boxes):

    height, width = image.shape[:2]

    if not boxes:
        return [], {}

    # Exclude wide text regions such as
    # full-width headlines from column analysis.

    body_boxes = [
        box for box in boxes
        if box["width"] < (
            width * SPANNING_BOX_WIDTH_RATIO
        )
    ]

    if len(body_boxes) < MIN_COLUMN_TEXT_BOXES * 2:
        return [], {
            "reason": "INSUFFICIENT_BODY_BOXES"
        }

    median_height = float(
        np.median([
            box["height"]
            for box in body_boxes
        ])
    )

    body_y1 = min(
        box["bbox"][1]
        for box in body_boxes
    )

    body_y2 = max(
        box["bbox"][3]
        for box in body_boxes
    )

    body_height = body_y2 - body_y1

    if body_height < (
        height * MIN_BODY_VERTICAL_COVERAGE
    ):
        return [], {
            "reason": "INSUFFICIENT_VERTICAL_COVERAGE"
        }

    occupancy = create_occupancy_mask(
        image,
        body_boxes
    )

    body_mask = occupancy[
        body_y1:body_y2, :
    ]

    # Calculate vertical text occupancy.

    projection = np.mean(
        body_mask > 0,
        axis=0
    )

    minimum_gap = max(
        3,
        int(
            median_height
            * MIN_GUTTER_WIDTH_FACTOR
        )
    )

    minimum_column_width = int(
        width * MIN_COLUMN_WIDTH_RATIO
    )

    whitespace = (
        projection <= MAX_COLUMN_OCCUPANCY
    )

    transitions = np.diff(
        np.pad(
            whitespace.astype(np.int8),
            (1, 1)
        )
    )

    starts = np.where(
        transitions == 1
    )[0]

    ends = np.where(
        transitions == -1
    )[0]

    gutters = []

    for start, end in zip(starts, ends):

        start = int(start)
        end = int(end)

        gap_width = end - start

        if gap_width < minimum_gap:
            continue

        center = (start + end) // 2

        # Ignore external image margins.

        if center < minimum_column_width:
            continue

        if width - center < minimum_column_width:
            continue

        left_boxes = [
            box for box in body_boxes
            if box["bbox"][2] <= start
        ]

        right_boxes = [
            box for box in body_boxes
            if box["bbox"][0] >= end
        ]

        if (
            len(left_boxes) < MIN_COLUMN_TEXT_BOXES
            or len(right_boxes) < MIN_COLUMN_TEXT_BOXES
        ):
            continue

        # Verify that text exists on both sides
        # over a shared vertical range.

        shared_top = max(
            min(b["bbox"][1] for b in left_boxes),
            min(b["bbox"][1] for b in right_boxes)
        )

        shared_bottom = min(
            max(b["bbox"][3] for b in left_boxes),
            max(b["bbox"][3] for b in right_boxes)
        )

        shared_height = max(
            0,
            shared_bottom - shared_top
        )

        if shared_height < body_height * 0.30:
            continue

        gutters.append({
            "x1": start,
            "x2": end,
            "center_x": center,
            "width": gap_width,
            "mean_occupancy": round(
                float(
                    np.mean(projection[start:end])
                ),
                4
            )
        })

    # Prefer stronger whitespace gaps.

    gutters.sort(
        key=lambda g: (
            g["mean_occupancy"],
            -g["width"]
        )
    )

    selected = []

    for gutter in gutters:

        center = gutter["center_x"]

        if all(
            abs(center - g["center_x"])
            >= minimum_column_width
            for g in selected
        ):
            selected.append(gutter)

    selected.sort(
        key=lambda g: g["center_x"]
    )

    analysis = {
        "body_box_count": len(body_boxes),
        "median_text_height": median_height,
        "body_y1": body_y1,
        "body_y2": body_y2,
        "minimum_gap_width": minimum_gap,
        "total_gutters": len(selected),
        "estimated_columns": len(selected) + 1,
        "gutters": selected
    }

    return selected, analysis


def assign_region_ids(image, boxes, gutters):

    height, width = image.shape[:2]

    boundaries = (
        [0]
        + [g["center_x"] for g in gutters]
        + [width]
    )

    regions = []

    for index in range(len(boundaries) - 1):

        regions.append({
            "region_id": f"C{index + 1}",
            "type": "column",
            "bbox": [
                boundaries[index],
                0,
                boundaries[index + 1],
                height
            ],
            "box_ids": []
        })

    spanning_regions = []

    for box in boxes:

        x1, y1, x2, y2 = box["bbox"]

        crossed_boundaries = [
            boundary
            for boundary in boundaries[1:-1]
            if x1 < boundary < x2
        ]

        if crossed_boundaries:

            # Preserve spanning text instead of
            # forcing it into an individual column.

            region_id = f"S{box['id']}"

            box["region_id"] = region_id

            spanning_regions.append({
                "region_id": region_id,
                "type": "spanning_candidate",
                "bbox": box["bbox"].copy(),
                "box_ids": [box["id"]]
            })

            continue

        for region in regions:

            rx1, _, rx2, _ = region["bbox"]

            if x1 >= rx1 and x2 <= rx2:

                box["region_id"] = region[
                    "region_id"
                ]

                region["box_ids"].append(
                    box["id"]
                )

                break

        else:

            box["region_id"] = (
                f"UNASSIGNED_{box['id']}"
            )

    return regions + spanning_regions

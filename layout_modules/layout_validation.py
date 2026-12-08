"""Layout validation."""

import cv2
import json
from collections import Counter

READING_DIRECTION = "LTR"

def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )


def save_image(path, image):

    success, encoded = cv2.imencode(
        ".png",
        image
    )

    if not success:

        raise RuntimeError(
            f"Unable to save image: {path}"
        )

    encoded.tofile(str(path))


def create_layout_preview(
    image,
    boxes,
    regions,
    gutters,
    output_dir
):

    preview = image.copy()

    height, width = image.shape[:2]

    colors = [
        (0, 180, 0),
        (255, 0, 0),
        (180, 0, 180),
        (0, 165, 255)
    ]

    color_map = {}

    for index, region in enumerate(regions):

        color_map[region["region_id"]] = (
            colors[index % len(colors)]
        )

    # Draw detected column boundaries.

    for gutter in gutters:

        x = gutter["center_x"]

        cv2.line(
            preview,
            (x, 0),
            (x, height - 1),
            (0, 0, 255),
            2
        )

    save_image(
        output_dir / "column_boundaries_preview.png",
        preview
    )

    # Draw text boxes using region-specific colors.

    for box in boxes:

        x1, y1, x2, y2 = box["bbox"]

        region_id = box.get(
            "region_id",
            "UNKNOWN"
        )

        color = color_map.get(
            region_id,
            (0, 0, 255)
        )

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            2
        )

        cv2.putText(
            preview,
            region_id,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

    save_image(
        output_dir / "layout_regions_preview.png",
        preview
    )


def create_detection_preview(
    image,
    boxes,
    output_dir
):

    preview = image.copy()

    for box in boxes:

        x1, y1, x2, y2 = box["bbox"]

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2 - 1, y2 - 1),
            (0, 200, 0),
            2
        )

        cv2.putText(
            preview,
            f"T{box['id']}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 0, 255),
            1
        )

    save_image(
        output_dir / "text_detection_preview.png",
        preview
    )


def create_line_preview(
    image,
    lines,
    output_dir
):

    preview = image.copy()

    for line in lines:

        x1, y1, x2, y2 = line["bbox"]

        # Blue = multiple boxes merged.
        # Green = existing standalone box.

        color = (
            (255, 0, 0)
            if line["box_count"] > 1
            else (0, 180, 0)
        )

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            2
        )

        label = (
            f"L{line['line_id']}"
            f" ({line['box_count']})"
        )

        cv2.putText(
            preview,
            label,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1
        )

    save_image(
        output_dir / "text_line_grouping_preview.png",
        preview
    )


def validate_grouping(boxes, lines):

    original_ids = {
        box["id"]
        for box in boxes
    }

    grouped_ids = [
        box_id
        for line in lines
        for box_id in line["box_ids"]
    ]

    unique_ids = set(grouped_ids)

    missing_ids = sorted(
        original_ids - unique_ids
    )

    duplicate_count = (
        len(grouped_ids)
        - len(unique_ids)
    )

    merged_lines = sum(
        line["box_count"] > 1
        for line in lines
    )

    box_region_map = {
        box["id"]: box.get("region_id")
        for box in boxes
    }

    cross_region_lines = []

    for line in lines:

        region_ids = {
            box_region_map.get(box_id)
            for box_id in line["box_ids"]
        }

        if len(region_ids) > 1:

            cross_region_lines.append({
                "line_id": line["line_id"],
                "region_ids": sorted(
                    str(region)
                    for region in region_ids
                )
            })

    return {
        "original_boxes": len(boxes),

        "total_text_lines": len(lines),

        "merged_lines": merged_lines,

        "standalone_lines": (
            len(lines) - merged_lines
        ),

        "missing_box_ids": missing_ids,

        "duplicate_box_assignments": (
            duplicate_count
        ),

        "all_boxes_preserved": (
            not missing_ids
            and duplicate_count == 0
        ),

        "box_assignment_percent": (
            round(
                len(original_ids & unique_ids)
                / len(original_ids) * 100,
                2
            )
            if original_ids
            else None
        ),

        "cross_region_merge_count": len(
            cross_region_lines
        ),

        "cross_region_lines": cross_region_lines
    }


def validate_reading_order(boxes, lines, blocks):

    preservation = validate_text_blocks(
        boxes,
        lines,
        blocks
    )

    block_orders = [
        block["reading_order"]
        for block in blocks
    ]

    expected_block_orders = list(
        range(1, len(blocks) + 1)
    )

    line_map = {
        line["line_id"]: line
        for line in lines
    }

    line_orders = [
        line_map[line_id].get("reading_order")
        for block in blocks
        for line_id in block["line_ids"]
    ]

    expected_line_orders = list(
        range(1, len(lines) + 1)
    )

    valid_block_order = (
        block_orders == expected_block_orders
    )

    valid_line_order = (
        line_orders == expected_line_orders
    )

    is_valid = (
        preservation["all_boxes_preserved"]
        and preservation["all_lines_preserved"]
        and valid_block_order
        and valid_line_order
    )

    return {
        "reading_direction": READING_DIRECTION,
        "total_blocks": len(blocks),
        "total_lines": len(lines),
        "valid_block_order": valid_block_order,
        "valid_line_order": valid_line_order,
        "all_boxes_preserved": (
            preservation["all_boxes_preserved"]
        ),
        "all_lines_preserved": (
            preservation["all_lines_preserved"]
        ),
        "is_valid": is_valid,
        "status": (
            "NO_DETECTED_TEXT"
            if not boxes
            else "PASS" if is_valid
            else "FAIL"
        )
    }


def create_reading_order_preview(
    image,
    blocks,
    output_dir
):

    preview = image.copy()

    for block in blocks:

        x1, y1, x2, y2 = block["bbox"]

        order = block["reading_order"]

        color = (
            (0, 165, 255)
            if block["type"] == "spanning_block"
            else (0, 180, 0)
        )

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            3
        )

        label = f"ORDER {order}"

        cv2.rectangle(
            preview,
            (x1, y1),
            (x1 + 130, y1 + 30),
            color,
            -1
        )

        cv2.putText(
            preview,
            label,
            (x1 + 5, y1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

    save_image(
        output_dir / "reading_order_preview.png",
        preview
    )


def create_block_grouping_preview(
    image,
    blocks,
    output_dir
):

    preview = image.copy()

    colors = [
        (0, 165, 255),
        (0, 180, 0),
        (255, 0, 0),
        (180, 0, 180)
    ]

    for index, block in enumerate(blocks):

        x1, y1, x2, y2 = block["bbox"]

        color = colors[
            index % len(colors)
        ]

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            3
        )

        label = (
            f"B{block['block_id']} "
            f"{block['type']}"
        )

        cv2.putText(
            preview,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

    save_image(
        output_dir / "text_block_grouping_preview.png",
        preview
    )

    # Additional hierarchical preview.

    hierarchy_preview = preview.copy()

    for block in blocks:

        for child in block.get("children", []):

            x1, y1, x2, y2 = child["bbox"]

            cv2.rectangle(
                hierarchy_preview,
                (x1, y1),
                (x2 - 1, y2 - 1),
                (0, 0, 255),
                2
            )

    save_image(
        output_dir / "hierarchical_blocks_preview.png",
        hierarchy_preview
    )


def validate_text_blocks(boxes, lines, blocks):

    expected_boxes = {
        box["id"]
        for box in boxes
    }

    expected_lines = {
        line["line_id"]
        for line in lines
    }

    box_counts = Counter(
        box_id
        for block in blocks
        for box_id in block["box_ids"]
    )

    line_counts = Counter(
        line_id
        for block in blocks
        for line_id in block["line_ids"]
    )

    missing_boxes = sorted(
        expected_boxes - set(box_counts)
    )

    missing_lines = sorted(
        expected_lines - set(line_counts)
    )

    duplicate_boxes = sorted([
        box_id
        for box_id, count in box_counts.items()
        if count > 1
    ])

    duplicate_lines = sorted([
        line_id
        for line_id, count in line_counts.items()
        if count > 1
    ])

    unexpected_boxes = sorted(
        set(box_counts) - expected_boxes
    )

    unexpected_lines = sorted(
        set(line_counts) - expected_lines
    )

    return {
        "total_text_boxes": len(boxes),
        "total_text_lines": len(lines),
        "total_blocks": len(blocks),

        "missing_box_ids": missing_boxes,
        "missing_line_ids": missing_lines,

        "duplicate_box_ids": duplicate_boxes,
        "duplicate_line_ids": duplicate_lines,

        "unexpected_box_ids": unexpected_boxes,
        "unexpected_line_ids": unexpected_lines,

        "all_boxes_preserved": not (
            missing_boxes
            or duplicate_boxes
            or unexpected_boxes
        ),

        "all_lines_preserved": not (
            missing_lines
            or duplicate_lines
            or unexpected_lines
        )
    }

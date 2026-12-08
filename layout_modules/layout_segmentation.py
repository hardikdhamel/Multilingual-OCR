"""Layout segmentation."""

from pathlib import Path
from layout_modules.layout_detection import (
    detect_text_boxes,
    analyze_text_boxes,
    create_occupancy_mask,
    detect_column_gutters,
    assign_region_ids,
)
from layout_modules.layout_grouping import (
    group_text_lines,
    assign_line_regions,
    group_text_blocks,
    assign_reading_order,
    READING_DIRECTION,
)
from layout_modules.layout_validation import (
    save_json,
    save_image,
    create_layout_preview,
    create_detection_preview,
    create_line_preview,
    validate_grouping,
    validate_reading_order,
    create_reading_order_preview,
    create_block_grouping_preview,
    validate_text_blocks,
)



def segment_layout(image, image_path, segments_dir):
    """Generate ordered original crops and the existing segmentation.json contract."""
    segments_dir = Path(segments_dir)
    segments_dir.mkdir(parents=True, exist_ok=True)

    output_dir = segments_dir.parent

    # Create separate directory for layout images
    layout_dir = output_dir / "layout"
    layout_dir.mkdir(parents=True, exist_ok=True)
    boxes = detect_text_boxes(image)
    analysis = analyze_text_boxes(boxes)
    occupancy = create_occupancy_mask(image, boxes)
    gutters, column_analysis = detect_column_gutters(image, boxes)
    regions = assign_region_ids(image, boxes, gutters)
    lines, decisions = group_text_lines(boxes, occupancy)
    lines = assign_line_regions(lines, boxes)
    blocks = group_text_blocks(image, lines)
    blocks = assign_reading_order(image, blocks, lines)
    validation = validate_reading_order(boxes, lines, blocks)
    block_validation = validate_text_blocks(boxes, lines, blocks)
    grouping_validation = validate_grouping(boxes, lines)
    for name, data in {
        "text_boxes": boxes, "text_lines": lines, "text_blocks": blocks,
        "reading_order": blocks, "reading_order_validation": validation,
        "block_validation": block_validation, "column_analysis": column_analysis,
        "layout_regions": regions, "grouping_decisions": decisions,
        "layout_analysis": {"text_analysis": analysis, "grouping_validation": grouping_validation,
                            "block_validation": block_validation, "reading_order_validation": validation}
    }.items():
        save_json(data, output_dir / (name + ".json"))
    create_layout_preview(image, boxes, regions, gutters, layout_dir)
    create_detection_preview(image, boxes, layout_dir)
    create_line_preview(image, lines, layout_dir)
    create_block_grouping_preview(image, blocks, layout_dir)
    create_reading_order_preview(image, blocks, layout_dir)
    save_image(layout_dir / "text_occupancy_mask.png", occupancy)
    if not validation["is_valid"] or not block_validation["all_boxes_preserved"] or not block_validation["all_lines_preserved"]:
        raise RuntimeError("Layout validation failed; OCR stopped.")
    height, width = image.shape[:2]
    segments = []
    for block in sorted(blocks, key=lambda b: b["reading_order"]):
        order = block["reading_order"]
        x1, y1, x2, y2 = map(int, block["bbox"])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid bounding box for order {order}")
        filename = f"segment_{order:03d}.png"
        save_image(segments_dir / filename, image[y1:y2, x1:x2].copy())
        segments.append({"id": order, "filename": filename, "bbox": [x1,y1,x2,y2],
                         "width": x2-x1, "height": y2-y1, "reading_order": order,
                         "block_id": block["block_id"], "box_ids": block["box_ids"],
                         "line_ids": block["line_ids"], "children": block.get("children", [])})
    metadata = {"image": Path(image_path).name, "original_width": width,
                "original_height": height, "total_segments": len(segments),
                "reading_direction": READING_DIRECTION.lower(), "image_analysis": analysis,
                "segments": segments}
    save_json(metadata, segments_dir / "segmentation.json")
    return metadata

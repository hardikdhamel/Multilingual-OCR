"""Layout grouping."""

import numpy as np

MIN_VERTICAL_OVERLAP = 0.60
MIN_HEIGHT_SIMILARITY = 0.65
MAX_HORIZONTAL_GAP_RATIO = 0.75
MAX_CENTER_DISTANCE_RATIO = 0.35
GUTTER_WINDOW_HEIGHT_RATIO = 6.0
MIN_GUTTER_WIDTH_RATIO = 0.60
MAX_GUTTER_OCCUPANCY = 0.03
MIN_TITLE_HEIGHT_FACTOR = 1.5
MIN_TITLE_HORIZONTAL_OVERLAP = 0.60
MIN_TITLE_HEIGHT_SIMILARITY = 0.65
MAX_TITLE_VERTICAL_GAP_FACTOR = 0.65
MAX_TITLE_VERTICAL_OVERLAP_FACTOR = 0.35
READING_DIRECTION = "LTR"
MIN_SECTION_SPAN_RATIO = 0.80

def vertical_overlap(box_a, box_b):

    _, ay1, _, ay2 = box_a["bbox"]

    _, by1, _, by2 = box_b["bbox"]

    overlap = max(
        0,
        min(ay2, by2) - max(ay1, by1)
    )

    minimum_height = min(
        box_a["height"],
        box_b["height"]
    )

    return overlap / max(
        1,
        minimum_height
    )


def height_similarity(box_a, box_b):

    return min(
        box_a["height"],
        box_b["height"]
    ) / max(
        1,
        box_a["height"],
        box_b["height"]
    )


def horizontal_gap(box_a, box_b):

    ax1, _, ax2, _ = box_a["bbox"]

    bx1, _, bx2, _ = box_b["bbox"]

    return max(
        0,
        bx1 - ax2,
        ax1 - bx2
    )


def has_local_gutter(
    box_a,
    box_b,
    occupancy
):

    left, right = sorted(
        [box_a, box_b],
        key=lambda box: box["bbox"][0]
    )

    gap_start = left["bbox"][2]

    gap_end = right["bbox"][0]

    gap_width = gap_end - gap_start

    reference_height = min(
        left["height"],
        right["height"]
    )

    minimum_gutter_width = (
        reference_height
        * MIN_GUTTER_WIDTH_RATIO
    )

    if gap_width < minimum_gutter_width:

        return False

    center_y = int(
        (
            left["center_y"]
            + right["center_y"]
        ) / 2
    )

    half_window = int(
        reference_height
        * GUTTER_WINDOW_HEIGHT_RATIO
        / 2
    )

    y1 = max(
        0,
        center_y - half_window
    )

    y2 = min(
        occupancy.shape[0],
        center_y + half_window
    )

    region = occupancy[
        y1:y2,
        gap_start:gap_end
    ]

    if region.size == 0:

        return False

    occupied_ratio = float(
        np.count_nonzero(region)
        / region.size
    )

    return (
        occupied_ratio
        <= MAX_GUTTER_OCCUPANCY
    )


def evaluate_merge(
    box_a,
    box_b,
    occupancy
):
    # Prevent cross-region text merging.

    region_a = box_a.get("region_id")

    region_b = box_b.get("region_id")

    if (
        region_a is None
        or region_b is None
        or region_a != region_b
    ):

        return (
            False,
            "LAYOUT_REGION_MISMATCH",
            {}
        )

    overlap = vertical_overlap(
        box_a,
        box_b
    )

    similarity = height_similarity(
        box_a,
        box_b
    )

    gap = horizontal_gap(
        box_a,
        box_b
    )

    reference_height = min(
        box_a["height"],
        box_b["height"]
    )

    center_distance = abs(
        box_a["center_y"]
        - box_b["center_y"]
    )

    metrics = {
        "vertical_overlap": round(
            overlap, 4
        ),

        "height_similarity": round(
            similarity, 4
        ),

        "horizontal_gap": gap,

        "center_distance": round(
            center_distance, 4
        )
    }

    if (
        box_a["type"] == "free"
        or box_b["type"] == "free"
    ):

        return (
            False,
            "IRREGULAR_TEXT_REGION",
            metrics
        )

    if overlap < MIN_VERTICAL_OVERLAP:

        return (
            False,
            "VERTICAL_ALIGNMENT_MISMATCH",
            metrics
        )

    if similarity < MIN_HEIGHT_SIMILARITY:

        return (
            False,
            "TEXT_HEIGHT_MISMATCH",
            metrics
        )

    if center_distance > (
        reference_height
        * MAX_CENTER_DISTANCE_RATIO
    ):

        return (
            False,
            "CENTER_ALIGNMENT_MISMATCH",
            metrics
        )

    if gap > (
        reference_height
        * MAX_HORIZONTAL_GAP_RATIO
    ):

        return (
            False,
            "HORIZONTAL_GAP_TOO_LARGE",
            metrics
        )

    if has_local_gutter(
        box_a,
        box_b,
        occupancy
    ):

        return (
            False,
            "POSSIBLE_COLUMN_GUTTER",
            metrics
        )

    return (
        True,
        "COMPATIBLE_TEXT_BOXES",
        metrics
    )


def build_text_line(members):

    x1 = min(
        box["bbox"][0]
        for box in members
    )

    y1 = min(
        box["bbox"][1]
        for box in members
    )

    x2 = max(
        box["bbox"][2]
        for box in members
    )

    y2 = max(
        box["bbox"][3]
        for box in members
    )

    return {
        "bbox": [x1, y1, x2, y2],

        "width": x2 - x1,

        "height": y2 - y1,

        "median_text_height": float(
            np.median([
                box["height"]
                for box in members
            ])
        ),

        "center_y": float(
            np.median([
                box["center_y"]
                for box in members
            ])
        ),

        "box_ids": [
            box["id"]
            for box in members
        ],

        "box_count": len(members)
    }


def group_text_lines(boxes, occupancy):

    sorted_boxes = sorted(
        boxes,
        key=lambda box: (
            box["bbox"][0],
            box["center_y"]
        )
    )

    groups = []

    decisions = []

    for box in sorted_boxes:

        candidates = []

        for group_index, members in enumerate(
            groups
        ):

            rightmost = max(
                members,
                key=lambda item: item["bbox"][2]
            )

            # Ignore unrelated vertical regions.

            if abs(
                box["center_y"]
                - rightmost["center_y"]
            ) > max(
                box["height"],
                rightmost["height"]
            ):

                continue

            allowed, reason, metrics = (
                evaluate_merge(
                    rightmost,
                    box,
                    occupancy
                )
            )

            # Protect against gradual vertical drift.

            group_line = build_text_line(
                members
            )

            group_height = group_line[
                "median_text_height"
            ]

            group_center_distance = abs(
                box["center_y"]
                - group_line["center_y"]
            )

            if allowed and (
                group_center_distance
                > group_height
                * MAX_CENTER_DISTANCE_RATIO
            ):

                allowed = False

                reason = (
                    "GROUP_ALIGNMENT_MISMATCH"
                )

            record = {
                "existing_box_id": rightmost["id"],
                "candidate_box_id": box["id"],
                "group_index": group_index + 1,
                "eligible": allowed,
                "reason": reason,
                "metrics": metrics,
                "selected": False
            }

            decisions.append(record)

            if allowed:

                score = (
                    metrics["horizontal_gap"]
                    / max(1, group_height)
                    + group_center_distance
                    / max(1, group_height)
                )

                candidates.append(
                    (
                        score,
                        group_index,
                        record
                    )
                )

        if candidates:

            _, best_group, record = min(
                candidates,
                key=lambda item: item[0]
            )

            groups[best_group].append(box)

            record["selected"] = True

        else:

            groups.append([box])

    lines = [
        build_text_line(members)
        for members in groups
    ]

    # Visual order only.
    # Final document reading order is a later phase.

    lines.sort(
        key=lambda line: (
            line["bbox"][1],
            line["bbox"][0]
        )
    )

    for index, line in enumerate(
        lines,
        start=1
    ):

        line["line_id"] = index

    return lines, decisions


def union_bbox(items):

    return [
        min(item["bbox"][0] for item in items),
        min(item["bbox"][1] for item in items),
        max(item["bbox"][2] for item in items),
        max(item["bbox"][3] for item in items)
    ]


def horizontal_overlap(box_a, box_b):

    overlap = max(
        0,
        min(box_a[2], box_b[2])
        - max(box_a[0], box_b[0])
    )

    minimum_width = min(
        box_a[2] - box_a[0],
        box_b[2] - box_b[0]
    )

    return overlap / max(1, minimum_width)


def get_line_height(line):

    return float(
        line.get(
            "median_text_height",
            line["bbox"][3] - line["bbox"][1]
        )
    )


def assign_line_regions(lines, boxes):

    box_region_map = {
        box["id"]: box.get("region_id")
        for box in boxes
    }

    for line in lines:

        region_ids = {
            box_region_map.get(box_id)
            for box_id in line["box_ids"]
        }

        if None in region_ids:
            raise ValueError(
                f"Missing region for line "
                f"{line['line_id']}"
            )

        if len(region_ids) != 1:
            raise ValueError(
                f"Cross-region line detected: "
                f"{line['line_id']}"
            )

        line["region_id"] = next(
            iter(region_ids)
        )

    return lines


def can_merge_title_lines(line_a, line_b):

    bbox_a = line_a["bbox"]
    bbox_b = line_b["bbox"]

    height_a = get_line_height(line_a)
    height_b = get_line_height(line_b)

    minimum_height = min(
        height_a,
        height_b
    )

    maximum_height = max(
        height_a,
        height_b
    )

    height_similarity = (
        minimum_height
        / max(1, maximum_height)
    )

    overlap = horizontal_overlap(
        bbox_a,
        bbox_b
    )

    vertical_gap = (
        bbox_b[1] - bbox_a[3]
    )

    center_a = (
        bbox_a[1] + bbox_a[3]
    ) / 2

    center_b = (
        bbox_b[1] + bbox_b[3]
    ) / 2

    if center_b <= center_a:
        return False

    if height_similarity < MIN_TITLE_HEIGHT_SIMILARITY:
        return False

    if overlap < MIN_TITLE_HORIZONTAL_OVERLAP:
        return False

    if vertical_gap > (
        maximum_height
        * MAX_TITLE_VERTICAL_GAP_FACTOR
    ):
        return False

    if vertical_gap < (
        -minimum_height
        * MAX_TITLE_VERTICAL_OVERLAP_FACTOR
    ):
        return False

    return True


def group_text_blocks(image, lines):

    if not lines:
        return []

    median_height = float(
        np.median([
            get_line_height(line)
            for line in lines
        ])
    )

    title_threshold = (
        median_height
        * MIN_TITLE_HEIGHT_FACTOR
    )

    blocks = []

    def create_block(items, block_type, region_id):

        bbox = union_bbox(items)

        return {
            "type": block_type,
            "region_id": region_id,
            "bbox": bbox,
            "width": bbox[2] - bbox[0],
            "height": bbox[3] - bbox[1],
            "line_ids": [
                line["line_id"]
                for line in items
            ],
            "line_count": len(items),
            "box_ids": sorted({
                box_id
                for line in items
                for box_id in line["box_ids"]
            })
        }

    # ======================================
    # 1. Separate spanning lines and columns
    # ======================================

    spanning_lines = []

    column_groups = {}

    for line in lines:

        region_id = line["region_id"]

        if region_id.startswith("S"):

            spanning_lines.append(line)

        else:

            column_groups.setdefault(
                region_id,
                []
            ).append(line)

    # ======================================
    # 2. Group spanning headline lines
    # ======================================

    spanning_lines.sort(
        key=lambda line: line["bbox"][1]
    )

    current_group = []

    for line in spanning_lines:

        if not current_group:

            current_group = [line]

            continue

        previous = current_group[-1]

        if (
            get_line_height(previous) >= title_threshold
            and get_line_height(line) >= title_threshold
            and can_merge_title_lines(previous, line)
        ):

            current_group.append(line)

        else:

            blocks.append(
                create_block(
                    current_group,
                    "spanning_block",
                    "SPANNING"
                )
            )

            current_group = [line]

    if current_group:

        blocks.append(
            create_block(
                current_group,
                "spanning_block",
                "SPANNING"
            )
        )

    # ======================================
    # 3. Generate column-level blocks
    # ======================================

    for region_id, region_lines in column_groups.items():

        region_lines.sort(
            key=lambda line: (
                line["bbox"][1],
                line["bbox"][0]
            )
        )

        block = create_block(
            region_lines,
            "column" if region_id.startswith("C")
            else "unassigned_region",
            region_id
        )

        # Detect multiline titles within
        # individual column regions.

        title_groups = []

        current_title = []

        for line in region_lines:

            is_title = (
                get_line_height(line)
                >= title_threshold
            )

            if not is_title:

                if current_title:

                    title_groups.append(
                        create_block(
                            current_title,
                            "title_candidate",
                            region_id
                        )
                    )

                    current_title = []

                continue

            if not current_title:

                current_title = [line]

            elif can_merge_title_lines(
                current_title[-1],
                line
            ):

                current_title.append(line)

            else:

                title_groups.append(
                    create_block(
                        current_title,
                        "title_candidate",
                        region_id
                    )
                )

                current_title = [line]

        if current_title:

            title_groups.append(
                create_block(
                    current_title,
                    "title_candidate",
                    region_id
                )
            )

        block["children"] = title_groups

        blocks.append(block)

    

    return blocks


def assign_reading_order(image, blocks, lines):

    if not blocks:
        return []

    image_height, image_width = image.shape[:2]

    line_map = {
        line["line_id"]: line
        for line in lines
    }

    # Identify full-width spanning blocks.

    separators = [
        block for block in blocks
        if (
            block["type"] == "spanning_block"
            and block["width"] >= (
                image_width * MIN_SECTION_SPAN_RATIO
            )
        )
    ]

    separators.sort(
        key=lambda block: block["bbox"][1]
    )

    separator_ids = {
        id(block)
        for block in separators
    }

    # Create vertical section boundaries.

    boundaries = [
        (
            block["bbox"][1]
            + block["bbox"][3]
        ) / 2
        for block in separators
    ]

    sections = {
        index: []
        for index in range(len(separators) + 1)
    }

    def get_section(center_y):

        return sum(
            center_y > boundary
            for boundary in boundaries
        )

    def rebuild_block(block, selected_lines):

        bbox = union_bbox(selected_lines)

        selected_ids = {
            line["line_id"]
            for line in selected_lines
        }

        result = {
            **block,
            "bbox": bbox,
            "width": bbox[2] - bbox[0],
            "height": bbox[3] - bbox[1],
            "line_ids": [
                line["line_id"]
                for line in selected_lines
            ],
            "line_count": len(selected_lines),
            "box_ids": sorted({
                box_id
                for line in selected_lines
                for box_id in line["box_ids"]
            })
        }

        # Preserve hierarchical title metadata.

        children = []

        for child in block.get("children", []):

            child_lines = [
                line_map[line_id]
                for line_id in child["line_ids"]
                if line_id in selected_ids
            ]

            if child_lines:

                children.append(
                    rebuild_block(
                        child,
                        child_lines
                    )
                )

        result["children"] = children

        return result

    # Split existing blocks into vertical sections.

    for block in blocks:

        if id(block) in separator_ids:
            continue

        section_lines = {}

        for line_id in block["line_ids"]:

            line = line_map[line_id]

            center_y = (
                line["bbox"][1]
                + line["bbox"][3]
            ) / 2

            section_id = get_section(center_y)

            section_lines.setdefault(
                section_id,
                []
            ).append(line)

        for section_id, members in section_lines.items():

            members.sort(
                key=lambda line: (
                    line["bbox"][1],
                    line["bbox"][0]
                )
            )

            new_block = rebuild_block(
                block,
                members
            )

            new_block["section_id"] = section_id

            sections[section_id].append(new_block)

    # Arrange sections from top to bottom.

    ordered_blocks = []

    for section_id in range(len(separators) + 1):

        section_blocks = sections[section_id]

        def sort_key(block):

            region_id = block["region_id"]

            if (
                region_id.startswith("C")
                and region_id[1:].isdigit()
            ):

                column_number = int(region_id[1:])

                return (
                    0,
                    column_number,
                    block["bbox"][1]
                )

            return (
                1,
                block["bbox"][0],
                block["bbox"][1]
            )

        section_blocks.sort(key=sort_key)

        ordered_blocks.extend(section_blocks)

        if section_id < len(separators):

            separator = separators[section_id].copy()

            separator["section_id"] = section_id

            ordered_blocks.append(separator)

    # Assign final block and line reading order.

    line_order = 1

    for index, block in enumerate(
        ordered_blocks,
        start=1
    ):

        block["block_id"] = index

        block["reading_order"] = index

        block["reading_direction"] = READING_DIRECTION

        for line_id in block["line_ids"]:

            line_map[line_id]["reading_order"] = (
                line_order
            )

            line_order += 1

    return ordered_blocks

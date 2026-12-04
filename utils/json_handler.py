
import json
import re

from pathlib import Path
from datetime import datetime
from uuid import uuid4

from config import OUTPUT_DIR

from prompts.translation_prompt import (
    SUPPORTED_CODES
)


# ==========================================
# CREATE UNIQUE REQUEST DIRECTORY
# ==========================================

def create_output_directory(image_path):

    image_path = Path(image_path)

    image_name = re.sub(
        r'[^\w.-]+',
        '_',
        image_path.stem
    ).strip("._")[:80]

    if not image_name:
        image_name = "image"

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    request_id = uuid4().hex

    directory_name = (
        f"{image_name}_{timestamp}_{request_id}"
    )

    output_dir = OUTPUT_DIR / directory_name

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    return output_dir


# ==========================================
# GENERIC JSON SAVING
# ==========================================

def write_json(data: dict, output_path):

    output_path = Path(output_path)

    if not isinstance(data, dict):

        raise ValueError(
            "JSON data must be a dictionary."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"JSON saved: {output_path}")

    return output_path


# ==========================================
# LOAD INPUT JSON
# ==========================================

def load_input_json(json_path):

    json_path = Path(json_path)

    if not json_path.is_file():

        raise FileNotFoundError(
            f"JSON file not found: {json_path}"
        )

    with open(
        json_path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):

        raise ValueError(
            "Invalid JSON structure."
        )

    if "image" not in data or "text" not in data:

        raise ValueError(
            "JSON must contain image and text fields."
        )

    if (
        not isinstance(data["image"], str)
        or not data["image"].strip()
    ):

        raise ValueError(
            "Invalid image filename."
        )

    if not isinstance(data["text"], str):

        raise ValueError(
            "Text must be a string."
        )

    if not data["text"].strip():

        raise ValueError(
            "Extracted text is empty."
        )

    return data


# ==========================================
# SAVE RAW OCR RESULT
# ==========================================

def save_raw_ocr(data: dict, output_dir):

    output_dir = Path(output_dir)

    return write_json(
        data,
        output_dir / "combined_ocr.json"
    )


# ==========================================
# SAVE CLEANED OCR RESULT
# ==========================================

def save_cleaned_ocr(
    image_name: str,
    cleaned_text: str,
    output_dir,
    status: str = "unknown"
):

    output_dir = Path(output_dir)

    data = {
        "image": image_name,
        "status": status,
        "text": cleaned_text
    }

    return write_json(
        data,
        output_dir / "cleaned_ocr.json"
    )


# ==========================================
# SAVE CLEANING REPORT
# ==========================================

def save_cleaning_report(
    image_name: str,
    raw_text: str,
    cleaned_text: str,
    changes: list,
    warnings: list,
    output_dir,
    status: str = "unknown"
):

    output_dir = Path(output_dir)

    raw_characters = len(raw_text)
    cleaned_characters = len(cleaned_text)

    character_reduction = (
        raw_characters - cleaned_characters
    )

    reduction_percentage = (
        round(
            character_reduction
            / raw_characters * 100,
            2
        )
        if raw_characters
        else 0.0
    )

    report = {
        "image": image_name,

        "ocr_status": status,

        "raw_characters": raw_characters,

        "cleaned_characters": cleaned_characters,

        "character_reduction": character_reduction,

        "reduction_percentage": reduction_percentage,

        "total_changes": len(changes),

        "total_warnings": len(warnings),

        "changes": changes,

        "warnings": warnings
    }

    return write_json(
        report,
        output_dir / "cleaning_report.json"
    )


# ==========================================
# SAVE OCR DIAGNOSTICS
# ==========================================

def save_ocr_diagnostics(
    diagnostics: dict,
    output_dir
):

    output_dir = Path(output_dir)

    return write_json(
        diagnostics,
        output_dir / "ocr_diagnostics.json"
    )


# ==========================================
# VALIDATE FINAL JSON
# ==========================================

def validate_final_result(data: dict):

    if not isinstance(data, dict):

        raise ValueError(
            "Final result must be a dictionary."
        )

    expected_fields = {
        "image",
        "lang",
        "lang_code",
        "text",
        "en"
    }

    if set(data.keys()) != expected_fields:

        raise ValueError(
            "Final JSON structure is invalid."
        )

    for field in [
        "image",
        "lang",
        "lang_code",
        "text"
    ]:

        if (
            not isinstance(data[field], str)
            or not data[field].strip()
        ):

            raise ValueError(
                f"Invalid value for {field}."
            )

    if data["lang"] not in SUPPORTED_CODES:

        raise ValueError(
            "Unsupported language code."
        )

    if data["lang_code"] not in SUPPORTED_CODES:

        raise ValueError(
            "Unsupported language code."
        )

    if data["lang"] != data["lang_code"]:

        raise ValueError(
            "Language codes do not match."
        )

    if data["en"] is not None:

        if (
            not isinstance(data["en"], str)
            or not data["en"].strip()
        ):

            raise ValueError(
                "Invalid English translation."
            )

    return data


# ==========================================
# SAVE FINAL JSON
# ==========================================

def save_json(
    data: dict,
    input_path,
    output_dir=None
):

    data = validate_final_result(data)

    input_path = Path(input_path)

    if output_dir is None:

        output_dir = create_output_directory(
            input_path
        )

    output_dir = Path(output_dir)

    output_path = output_dir / "final_result.json"

    return write_json(
        data,
        output_path
    )


import json
import re
import os
import tempfile

from pathlib import Path
from datetime import datetime
from uuid import uuid4

from config import OUTPUT_DIR

from prompts.translation_prompt import SUPPORTED_CODES
from utils.hallucination_detector import (
    FORMULA,
    analyze_hallucinations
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
# DUPLICATE JSON KEY VALIDATION
# ==========================================

def unique_object(pairs):

    result = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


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

        data = json.load(
            file,
            object_pairs_hook=unique_object
        )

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

    status = data.get("status")

    if status in {
        "failed",
        "incomplete",
        "no_text"
    }:

        raise ValueError(
            f"OCR output is not ready: {status}"
        )

    pending = data.get("pending_segments", 0)

    if (
        type(pending) is not int
        or pending < 0
    ):

        raise ValueError(
            "Invalid pending segment count."
        )

    if pending > 0:

        raise ValueError(
            "OCR processing is not finished."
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


# ==========================================
# VALIDATE FINAL JSON
# ==========================================

def validate_final_result(
    data,
    expected_text=None,
    expected_image=None
):

    expected_fields = {
        "image",
        "lang",
        "lang_code",
        "text",
        "en"
    }

    if not isinstance(data, dict):

        raise ValueError(
            "Final result must be a dictionary."
        )

    if set(data.keys()) != expected_fields:

        raise ValueError(
            "Final JSON structure is invalid."
        )

    for field in expected_fields:

        if not isinstance(data[field], str):

            raise ValueError(
                f"Invalid value for {field}."
            )

    if not data["image"].strip():

        raise ValueError(
            "Image filename is empty."
        )

    if data["lang"] not in SUPPORTED_CODES:

        raise ValueError(
            "Unsupported language code."
        )

    if data["lang"] != data["lang_code"]:

        raise ValueError(
            "Language codes do not match."
        )

    # Protect original image filename.

    if (
        expected_image is not None
        and data["image"] != expected_image
    ):

        raise ValueError(
            "Original image filename changed."
        )

    # Protect cleaned OCR source text.

    if (
        expected_text is not None
        and data["text"] != expected_text
    ):

        raise ValueError(
            "Original OCR text changed."
        )

    if not data["text"].strip():

        raise ValueError(
            "OCR text is empty."
        )

    if not data["en"].strip():

        raise ValueError(
            "English translation is empty."
        )

    # English source should not be rewritten.

    if (
        data["lang_code"] == "en"
        and data["en"] != data["text"]
    ):

        raise ValueError(
            "English source text was modified."
        )

    return data



# ==========================================
# TRANSLATION QUALITY ANALYSIS
# ==========================================

def analyze_final_result(
    data,
    expected_text=None,
    expected_image=None
):

    validate_final_result(
        data,
        expected_text=expected_text,
        expected_image=expected_image
    )

    warnings = []

    source = data["text"]
    translation = data["en"]

    # Analyze OCR source.

    source_analysis = analyze_hallucinations(
        source
    )

    if source_analysis["requires_review"]:

        warnings.append({
            "type": "suspicious_ocr_content",
            "message": (
                "Suspicious OCR patterns detected."
            ),
            "findings": source_analysis["findings"]
        })

    # Analyze translated text.

    translation_analysis = analyze_hallucinations(
        translation
    )

    if translation_analysis["requires_review"]:

        warnings.append({
            "type": "suspicious_translation",
            "message": (
                "Suspicious translation patterns detected."
            ),
            "findings": translation_analysis["findings"]
        })

    # Detect possibly added formulas.

    for match in FORMULA.finditer(translation):

        formula = match.group()

        if formula not in source:

            warnings.append({
                "type": "possible_added_formula",
                "text": formula,
                "requires_review": True
            })

    return {
        "image": data["image"],
        "valid": True,
        "requires_review": bool(warnings),
        "source_characters": len(source),
        "translation_characters": len(translation),
        "source_analysis": source_analysis,
        "translation_analysis": translation_analysis,
        "warnings": warnings
    }


# ==========================================
# ATOMIC JSON WRITING
# ==========================================

def write_json_file(data, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            suffix=".tmp",
            delete=False
        ) as file:

            temp_path = Path(file.name)

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        os.replace(
            temp_path,
            output_path
        )

    finally:

        if (
            temp_path is not None
            and temp_path.exists()
        ):

            temp_path.unlink()

    return output_path


# ==========================================
# SAVE TEXT PRESENCE REPORT
# ==========================================

def save_text_presence_report(
    data,
    output_dir
):

    return write_json_file(
        data,
        Path(output_dir)
        / "text_presence_report.json"
    )


# ==========================================
# SAVE HALLUCINATION REPORT
# ==========================================

def save_hallucination_report(
    data,
    output_dir
):

    return write_json_file(
        data,
        Path(output_dir)
        / "hallucination_report.json"
    )


# ==========================================
# SAVE OUTPUT VALIDATION REPORT
# ==========================================

def save_validation_report(
    data,
    output_dir
):

    return write_json_file(
        data,
        Path(output_dir)
        / "validation_report.json"
    )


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


# ==========================================
# FORMAT TEXT LINE BY LINE
# ==========================================

def format_line_by_line(text: str) -> str:

    lines = []

    for paragraph in text.splitlines():

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        sentences = re.split(
            r"(?<=[.!?।॥])\s+",
            paragraph
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if sentence:
                lines.append(sentence)

    return "\n".join(lines)


# ==========================================
# SAVE FINAL RESULT AS TEXT FILE
# ==========================================

def save_final_text(data: dict, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "final_result.txt"

    original_text = format_line_by_line(
        data["text"]
    )

    translated_text = format_line_by_line(
        data["en"]
    )

    content = (
        "=" * 70 + "\n"
        "ORIGINAL TEXT\n"
        + "=" * 70 + "\n\n"
        + original_text
        + "\n\n"
        + "=" * 70 + "\n"
        "ENGLISH TRANSLATION\n"
        + "=" * 70 + "\n\n"
        + translated_text
        + "\n"
    )

    output_path.write_text(
        content,
        encoding="utf-8"
    )

    print(f"Final text saved: {output_path}")

    return output_path
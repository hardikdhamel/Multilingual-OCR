import json
import time
import shutil

from pathlib import Path

from config import validate_config

from services.ocr_client import (
    extract_text,
    OCREmptyTextError
)

from services.ollama_client import (
    detect_and_translate,
    TranslationResponseError
)

from utils.segmentation import (
    load_image,
    generate_segments,
)

from utils.preprocessing import prepare_ocr_image

from utils.text_presence import detect_text_presence

from utils.hallucination_detector import (
    analyze_hallucinations
)

from utils.text_normalizer import clean_text

from utils.json_handler import (
    create_output_directory,
    load_input_json,
    save_raw_ocr,
    save_cleaned_ocr,
    save_cleaning_report,
    save_ocr_diagnostics,
    save_text_presence_report,
    save_hallucination_report,
    save_validation_report,
    analyze_final_result,
    validate_final_result,
    write_json_file,
    save_json,
    save_final_text,
)


# ==========================================
# EXTRACT AND CLEAN INDIVIDUAL SEGMENTS
# ==========================================

def process_segments(
    image_path,
    segments_dir,
    output_dir
):

    image_path = Path(image_path)
    segments_dir = Path(segments_dir)
    output_dir = Path(output_dir)

    metadata = json.loads(
        (segments_dir / "segmentation.json")
        .read_text(encoding="utf-8")
    )

    segments = sorted(
        metadata["segments"],
        key=lambda item: item["reading_order"]
    )

    if not segments:

        raise ValueError(
            "No image segments generated."
        )

    total = len(segments)

    raw_results = []
    cleaned_results = []

    failed = []
    skipped = []

    presence_results = []
    hallucination_results = []
    cleaning_results = []

    diagnostics = {
        "image": image_path.name,
        "segments": []
    }

    timings = {
        "preprocessing": 0.0,
        "text_detection": 0.0,
        "ocr": 0.0,
        "cleaning": 0.0
    }

    started = time.perf_counter()

    # ======================================
    # SAVE INTERMEDIATE OUTPUTS
    # ======================================

    def persist(status):

        raw_text = "\n\n".join(
            item["text"]
            for item in raw_results
        )

        cleaned_text = "\n\n".join(
            item["text"]
            for item in cleaned_results
        )

        summary = {
            "total_segments": total,
            "successful_segments": len(cleaned_results),
            "failed_segments": failed,
            "skipped_segments": skipped,
            "pending_segments": (
                total - len(diagnostics["segments"])
            )
        }

        # Combined raw OCR.

        save_raw_ocr({
            "image": image_path.name,
            "status": status,
            **summary,
            "text": raw_text
        }, output_dir)

        # Individual raw OCR results.

        write_json_file({
            "image": image_path.name,
            "status": status,
            "segments": raw_results
        }, output_dir / "filtered_ocr_output.json")

        # Individual cleaned OCR results.

        write_json_file({
            "image": image_path.name,
            "status": status,
            "segments": cleaned_results
        }, output_dir / "cleaned_ocr_output.json")

        # Combined cleaned OCR.

        save_cleaned_ocr(
            image_path.name,
            cleaned_text,
            output_dir,
            status=status
        )

        # Text presence report.

        save_text_presence_report({
            "image": image_path.name,
            "status": status,
            "summary": {
                "total_segments": total,
                "checked": len(presence_results),
                "process": sum(
                    item["action"] == "PROCESS"
                    for item in presence_results
                ),
                "skip": sum(
                    item["action"] == "SKIP"
                    for item in presence_results
                ),
                "error": sum(
                    item["action"] == "ERROR"
                    for item in presence_results
                )
            },
            "results": presence_results
        }, output_dir)

        # Hallucination report.

        save_hallucination_report({
            "image": image_path.name,
            "status": status,
            "requires_review": any(
                item["requires_review"]
                for item in hallucination_results
            ),
            "segments": hallucination_results
        }, output_dir)

        # Combined cleaning report.

        all_changes = [
            {
                **change,
                "segment": item["image"]
            }
            for item in cleaning_results
            for change in item["changes"]
        ]

        all_warnings = [
            {
                **warning,
                "segment": item["image"]
            }
            for item in cleaning_results
            for warning in item["warnings"]
        ]

        save_cleaning_report(
            image_path.name,
            raw_text,
            cleaned_text,
            all_changes,
            all_warnings,
            output_dir,
            status=status
        )

        # Individual cleaning details.

        write_json_file({
            "image": image_path.name,
            "status": status,
            "segments": cleaning_results
        }, output_dir / "filtered_cleaning_report.json")

        # OCR diagnostics.

        diagnostics["status"] = status
        diagnostics["summary"] = summary

        diagnostics["timings"] = {
            key: round(value, 3)
            for key, value in timings.items()
        }

        diagnostics["timings"]["total"] = round(
            time.perf_counter() - started,
            3
        )

        diagnostics["requires_review"] = bool(
            failed or skipped or all_warnings
        )

        save_ocr_diagnostics(
            diagnostics,
            output_dir
        )

    # Save initial processing status.

    persist("incomplete")

    # ======================================
    # PROCESS EACH SEGMENT
    # ======================================

    for index, segment in enumerate(
        segments,
        start=1
    ):

        filename = segment["filename"]

        entry = {
            "segment": filename,
            "reading_order": segment["reading_order"]
        }

        segment_started = time.perf_counter()

        stage = "PREPROCESSING"

        print("\n" + "=" * 50)
        print(f"[{index}/{total}] {filename}")
        print("=" * 50)

        try:

            # ------------------------------
            # STEP 1: PREPROCESSING
            # ------------------------------

            tick = time.perf_counter()

            try:

                prepared, info = prepare_ocr_image(
                    segments_dir / filename,
                    output_dir / "ocr_prepared"
                )

            finally:

                duration = time.perf_counter() - tick

                timings["preprocessing"] += duration

                entry["preprocessing_seconds"] = round(
                    duration, 3
                )

            entry["preparation"] = info

            # ------------------------------
            # STEP 2: TEXT PRESENCE
            # ------------------------------

            stage = "TEXT_PRESENCE"

            tick = time.perf_counter()

            try:

                presence = detect_text_presence(
                    prepared
                )

            finally:

                duration = time.perf_counter() - tick

                timings["text_detection"] += duration

                entry["detection_seconds"] = round(
                    duration, 3
                )

            presence["segment"] = filename

            presence["reading_order"] = (
                segment["reading_order"]
            )

            text_exists = presence["text_exists"]

            if type(text_exists) is not bool:

                raise ValueError(
                    "Invalid text presence result."
                )

            presence_results.append(presence)

            entry["text_presence"] = presence

            print("Text exists:", text_exists)

            # Strict text presence gate.

            if not text_exists:

                skipped.append(filename)

                entry.update({
                    "status": "skipped",
                    "reason": "No text detected",
                    "character_count": 0,
                    "requires_review": True
                })

                print("Action: SKIP")
                print("No OCR request sent.")

                continue

            print("Action: PROCESS")

            # ------------------------------
            # STEP 3: OCR EXTRACTION
            # ------------------------------

            stage = "OCR_EXTRACTION"

            tick = time.perf_counter()

            try:

                result = extract_text(
                    str(prepared)
                )

            finally:

                duration = time.perf_counter() - tick

                timings["ocr"] += duration

                entry["ocr_seconds"] = round(
                    duration, 3
                )

            if isinstance(result, dict):

                raw = result.get("text")

            elif isinstance(result, str):

                raw = result

            else:

                raise TypeError(
                    "Unsupported OCR response type."
                )

            if not isinstance(raw, str):

                raise ValueError(
                    "Invalid OCR text response."
                )

            # Handle valid empty OCR responses.

            if not raw.strip():

                raise OCREmptyTextError(
                    "No text extracted from segment."
                )

            raw_results.append({
                "image": filename,
                "reading_order": segment["reading_order"],
                "text": raw
            })

            entry["text"] = raw
            entry["character_count"] = len(raw)

            print("\nRAW OCR TEXT:")
            print(raw)

            # ------------------------------
            # STEP 4: HALLUCINATION ANALYSIS
            # ------------------------------

            stage = "TEXT_CLEANING"

            tick = time.perf_counter()

            try:

                analysis = analyze_hallucinations(
                    raw
                )

                hallucination_results.append({
                    "image": filename,
                    "reading_order": segment["reading_order"],
                    **analysis
                })

                # --------------------------
                # STEP 5: SAFE TEXT CLEANING
                # --------------------------

                cleaned, changes, warnings = clean_text(
                    raw,
                    confirmed_repetitions=False
                )

                cleaning_results.append({
                    "image": filename,
                    "reading_order": segment["reading_order"],
                    "raw_characters": len(raw),
                    "cleaned_characters": len(cleaned),
                    "modified": raw != cleaned,
                    "changes": changes,
                    "warnings": warnings,
                    "requires_review": bool(warnings)
                })

                if not cleaned.strip():

                    raise ValueError(
                        "No text remains after cleaning."
                    )

            finally:

                duration = time.perf_counter() - tick

                timings["cleaning"] += duration

                entry["cleaning_seconds"] = round(
                    duration, 3
                )

            cleaned_results.append({
                "image": filename,
                "reading_order": segment["reading_order"],
                "text": cleaned
            })

            entry.update({
                "status": "success",
                "cleaned_text": cleaned,
                "cleaned_characters": len(cleaned),
                "requires_review": (
                    bool(warnings)
                    or analysis["requires_review"]
                )
            })

            print("\nCLEANED OCR TEXT:")
            print(cleaned)

            print(
                "Hallucination findings:",
                analysis["total_findings"]
            )

            print("Cleaning changes:", len(changes))
            print("Warnings:", len(warnings))

        # ==================================
        # EMPTY OCR RESPONSE
        # ==================================

        except OCREmptyTextError as error:

            failed.append(filename)

            entry.update({
                "status": "empty",
                "stage": stage,
                "error": str(error),
                "character_count": 0,
                "requires_review": True
            })

            print("OCR Result: No Text")
            print("Moving to next segment...")

        # ==================================
        # ACTUAL PROCESSING ERROR
        # ==================================

        except Exception as error:

            failed.append(filename)

            if stage in {
                "PREPROCESSING",
                "TEXT_PRESENCE"
            }:

                presence_results.append({
                    "segment": filename,
                    "reading_order": segment["reading_order"],
                    "text_exists": None,
                    "action": "ERROR",
                    "stage": stage,
                    "error": str(error)
                })

            entry.update({
                "status": "failed",
                "stage": stage,
                "error": str(error),
                "error_type": type(error).__name__,
                "requires_review": True
            })

            print(f"{stage} failed: {error}")
            print("Moving to next segment...")

        # ==================================
        # SAVE SEGMENT PROGRESS
        # ==================================

        finally:

            entry["elapsed_seconds"] = round(
                time.perf_counter() - segment_started,
                3
            )

            diagnostics["segments"].append(entry)

            persist("incomplete")

    # ======================================
    # FINAL OCR STATUS
    # ======================================

    if not cleaned_results:

        if len(skipped) == total and not failed:

            persist("no_text")

            raise ValueError(
                "No text detected in the uploaded image."
            )

        persist("failed")

        raise RuntimeError(
            "OCR failed: No usable text extracted. "
            f"Diagnostics: {output_dir}"
        )

    status = "partial" if failed else "complete"

    persist(status)

    print("\n" + "=" * 50)
    print("OCR PROCESSING SUMMARY")
    print("=" * 50)

    print("Total segments :", total)
    print("Successful     :", len(cleaned_results))
    print("Skipped        :", len(skipped))
    print("Failed         :", len(failed))
    print("Status         :", status)

    print(
        "Requires review:",
        diagnostics["requires_review"]
    )

    print("=" * 50)

    return "\n\n".join(
        item["text"]
        for item in cleaned_results
    )


# ==========================================
# LANGUAGE DETECTION AND TRANSLATION
# ==========================================

def process_json(
    json_path: str,
    output_dir=None,
    *,
    prepared_text=None
) -> dict:

    validate_config()

    started = time.perf_counter()

    input_data = load_input_json(json_path)

    status = input_data.get(
        "status",
        "unknown"
    )

    if status in {
        "failed",
        "incomplete",
        "no_text"
    }:

        raise ValueError(
            "OCR output is not ready for translation."
        )

    if input_data.get("pending_segments", 0) > 0:

        raise ValueError(
            "OCR processing is not finished."
        )

    if status == "partial":

        print(
            "Warning: Translating available text. "
            "Some segments failed."
        )

    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else create_output_directory(
            input_data["image"]
        )
    )

    raw = input_data["text"]

    # Preserve the original combined OCR.

    if (
        Path(json_path).resolve()
        != (output_dir / "combined_ocr.json").resolve()
    ):

        save_raw_ocr(
            input_data,
            output_dir
        )

    # ======================================
    # USE ALREADY CLEANED SEGMENTS
    # ======================================

    if prepared_text is not None:

        if not isinstance(prepared_text, str):

            raise TypeError(
                "Prepared text must be a string."
            )

        cleaned = prepared_text

    else:

        # Support direct JSON processing.

        cleaned, changes, warnings = clean_text(raw)

        save_cleaned_ocr(
            input_data["image"],
            cleaned,
            output_dir,
            status=status
        )

        save_cleaning_report(
            input_data["image"],
            raw,
            cleaned,
            changes,
            warnings,
            output_dir,
            status=status
        )

        save_hallucination_report({
            "image": input_data["image"],
            "status": status,
            **analyze_hallucinations(raw)
        }, output_dir)

    if not cleaned.strip():

        raise ValueError(
            "No text remains after cleaning."
        )

    # ======================================
    # LANGUAGE DETECTION AND TRANSLATION
    # ======================================

    print("\n" + "=" * 50)
    print("LANGUAGE DETECTION AND TRANSLATION")
    print("=" * 50)

    print("Characters:", len(cleaned))
    print("Words:", len(cleaned.split()))

    translation_started = time.perf_counter()

    model_result = detect_and_translate(
        cleaned
    )

    translation_seconds = round(
        time.perf_counter() - translation_started,
        3
    )

    if model_result["en"] is None:

        raise TranslationResponseError(
            "No reliable English translation returned."
        )

    # ======================================
    # CONSTRUCT FINAL JSON
    # ======================================

    final = {
        "image": input_data["image"],
        "lang": model_result["lang"],
        "lang_code": model_result["lang_code"],
        "text": cleaned,
        "en": model_result["en"]
    }

    # English text does not require rewriting.

    if final["lang_code"] == "en":

        final["en"] = cleaned

    # ======================================
    # OUTPUT VALIDATION
    # ======================================

    try:

        final = validate_final_result(
            final,
            expected_text=cleaned,
            expected_image=input_data["image"]
        )

        validation = analyze_final_result(
            final,
            expected_text=cleaned,
            expected_image=input_data["image"]
        )

    except Exception as error:

        save_validation_report({
            "image": input_data["image"],
            "valid": False,
            "requires_review": True,
            "error": str(error)
        }, output_dir)

        raise

    validation["ocr_status"] = status

    validation["requires_review"] = bool(
        validation["requires_review"]
        or status == "partial"
        or input_data.get("skipped_segments")
    )

    validation["translation_seconds"] = (
        translation_seconds
    )

    validation["total_seconds"] = round(
        time.perf_counter() - started,
        3
    )

    save_validation_report(
        validation,
        output_dir
    )

    # ======================================
    # SAVE FINAL RESULT
    # ======================================

    save_json(
        final,
        json_path,
        output_dir=output_dir
    )

    # Save original and translated text
    save_final_text(
        final,
        output_dir
    )

    print("\n========== FINAL RESULT ==========")

    print(
        json.dumps(
            final,
            ensure_ascii=False,
            indent=4
        )
    )

    print("==================================")

    return final


# ==========================================
# COMPLETE MAIN PIPELINE
# ==========================================

def process_image(
    image_path: str,
    *,
    return_diagnostics=False
) -> dict:

    validate_config()

    started = time.perf_counter()

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if image_path.suffix.lower() not in {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    }:

        raise ValueError(
            "Unsupported image format."
        )

    output_dir = Path(
        create_output_directory(image_path)
    )

    print("\n" + "=" * 60)
    print("MULTILINGUAL OCR AND TRANSLATION")
    print("=" * 60)

    print("Image:", image_path.name)
    print("Output directory:", output_dir)

    # ======================================
    # STEP 1: SAVE ORIGINAL IMAGE
    # ======================================

    original_dir = output_dir / "original"

    original_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        image_path,
        original_dir / image_path.name
    )

    # ======================================
    # STEP 2: IMAGE SEGMENTATION
    # ======================================

    print("\n[1/4] Segmenting image...")

    segmentation_started = time.perf_counter()

    image = load_image(image_path)

    segments_dir = generate_segments(
        image=image,
        image_path=image_path,
        output_dir=output_dir
    )

    segmentation_seconds = round(
        time.perf_counter() - segmentation_started,
        3
    )

    print(
        "Segmentation completed in:",
        segmentation_seconds,
        "seconds"
    )

    # ======================================
    # STEP 3: OCR AND CLEANING
    # ======================================

    print(
        "\n[2/4] Text detection, OCR "
        "and text cleaning..."
    )

    cleaned = process_segments(
        image_path,
        segments_dir,
        output_dir
    )

    # ======================================
    # STEP 4: TRANSLATION AND VALIDATION
    # ======================================

    print(
        "\n[3/4] Language detection, "
        "translation and validation..."
    )

    result = process_json(
        str(output_dir / "combined_ocr.json"),
        output_dir=output_dir,
        prepared_text=cleaned
    )

    # ======================================
    # STEP 5: FINAL SUMMARY
    # ======================================

    total_seconds = round(
        time.perf_counter() - started,
        3
    )

    print(
        f"\n[4/4] Processing completed "
        f"in {total_seconds}s"
    )

    print("Output directory:", output_dir)

    if return_diagnostics:

        return (
            result,
            load_input_json(
                output_dir / "combined_ocr.json"
            )
        )

    return result
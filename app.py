import json
import time
import tempfile

from pathlib import Path

import streamlit as st

from PIL import Image

from config import (
    NGROK_URL,
    OCR_MODEL,
    OLLAMA_MODEL,
    validate_config
)

from services.pipeline import process_image


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multilingual OCR",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "result": None,
    "diagnostics": None,
    "ocr_warning": None,
    "processing_time": None,
    "uploader_key": 0
}

for key, default in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = default


def clear_result():

    st.session_state.result = None
    st.session_state.diagnostics = None
    st.session_state.ocr_warning = None
    st.session_state.processing_time = None


def reset_application():

    clear_result()

    st.session_state.uploader_key += 1


# ==========================================
# VALIDATE CONFIGURATION
# ==========================================

try:

    validate_config()

    config_error = None

except ValueError as error:

    config_error = str(error)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Model Configuration")

    st.subheader("Inference Strategy")

    st.info("Remote inference — Google Colab")

    st.divider()

    st.subheader("Text Presence Detection")

    st.code("EasyOCR — Detector Only")

    st.caption("Local CPU processing")

    st.divider()

    st.subheader("OCR Model")

    st.code(OCR_MODEL)

    st.divider()

    st.subheader("Translation Model")

    st.code(OLLAMA_MODEL)

    st.divider()

    st.subheader("Runtime Configuration")

    st.write(
        "**Ngrok:**",
        "Configured"
        if NGROK_URL
        else "Not configured"
    )

    if config_error:

        st.error(config_error)

    st.divider()

    st.button(
        "Reset Application",
        on_click=reset_application,
        width="stretch"
    )


# ==========================================
# MAIN APPLICATION
# ==========================================

st.title("Multilingual OCR & Translation")

st.caption(
    "Extract text from Indian language images, "
    "detect the language and translate into English."
)

st.divider()


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
    key=(
        f"image_uploader_"
        f"{st.session_state.uploader_key}"
    ),
    on_change=clear_result
)


# ==========================================
# IMAGE PREVIEW
# ==========================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        image.load()

        image_name = Path(
            uploaded_file.name.replace("\\", "/")
        ).name

        preview_col, details_col = st.columns(
            [2, 1]
        )

        with preview_col:

            st.subheader("Image Preview")

            st.image(
                image,
                width="stretch"
            )

        with details_col:

            st.subheader("Image Details")

            st.write(
                "**Filename:**",
                image_name
            )

            st.write(
                "**Format:**",
                image.format
            )

            st.write(
                "**Dimensions:**",
                f"{image.width} × {image.height}"
            )

            st.write(
                "**Size:**",
                f"{uploaded_file.size / 1024:.2f} KB"
            )

        st.divider()

        # ==================================
        # PROCESS IMAGE
        # ==================================

        if st.button(
            "Extract & Translate",
            type="primary",
            width="stretch",
            disabled=bool(config_error)
        ):

            clear_result()

            started = time.perf_counter()

            try:

                with st.spinner(
                    "Segmenting image, detecting text, "
                    "extracting, cleaning and translating. "
                    "Please wait..."
                ):

                    with tempfile.TemporaryDirectory() as temp_dir:

                        temp_path = (
                            Path(temp_dir) / image_name
                        )

                        temp_path.write_bytes(
                            uploaded_file.getvalue()
                        )

                        result, diagnostics = process_image(
                            str(temp_path),
                            return_diagnostics=True
                        )

                    st.session_state.result = result

                    st.session_state.diagnostics = (
                        diagnostics
                    )

                    st.session_state.processing_time = (
                        time.perf_counter() - started
                    )

                # ==========================
                # PROCESSING STATUS
                # ==========================

                status = diagnostics.get(
                    "status",
                    "unknown"
                )

                failed = len(
                    diagnostics.get(
                        "failed_segments", []
                    )
                )

                skipped = len(
                    diagnostics.get(
                        "skipped_segments", []
                    )
                )

                messages = []

                if status == "partial":

                    messages.append(
                        f"{failed} segment(s) failed "
                        "during processing. Translation "
                        "covers available text only."
                    )

                if skipped:

                    messages.append(
                        f"{skipped} segment(s) skipped "
                        "because no text was detected. "
                        "Review skipped regions for "
                        "possible missed text."
                    )

                if messages:

                    st.session_state.ocr_warning = (
                        "\n\n".join(messages)
                    )

                else:

                    st.success(
                        "OCR and translation "
                        "completed successfully!"
                    )

            # ==============================
            # ERROR HANDLING
            # ==============================

            except ValueError as error:

                if (
                    str(error)
                    == "No text detected in the uploaded image."
                ):

                    st.warning(
                        "No text detected in the "
                        "uploaded image."
                    )

                else:

                    st.error(
                        "Image processing could not "
                        "be completed."
                    )

                    with st.expander(
                        "View error details",
                        expanded=True
                    ):

                        st.code(
                            str(error),
                            language="text"
                        )

            except Exception as error:

                st.error(
                    "OCR and translation processing failed."
                )

                with st.expander(
                    "View error details",
                    expanded=True
                ):

                    st.code(
                        str(error),
                        language="text"
                    )

    except Exception as error:

        st.error(
            f"Unable to read image: {error}"
        )


# ==========================================
# DISPLAY RESULTS
# ==========================================

if st.session_state.result is not None:

    result = st.session_state.result

    diagnostics = (
        st.session_state.diagnostics or {}
    )

    st.divider()

    st.header("Processing Results")

    if st.session_state.ocr_warning:

        st.warning(
            st.session_state.ocr_warning
        )

    # ======================================
    # LANGUAGE AND TIME METRICS
    # ======================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Detected Language",
        result["lang"]
    )

    col2.metric(
        "Language Code",
        result["lang_code"]
    )

    col3.metric(
        "Processing Time",
        f"{st.session_state.processing_time:.2f}s"
    )

    st.divider()

    # ======================================
    # OCR PROCESSING SUMMARY
    # ======================================

    st.subheader("OCR Processing Summary")

    total = diagnostics.get(
        "total_segments", 0
    )

    successful = diagnostics.get(
        "successful_segments", 0
    )

    skipped = len(
        diagnostics.get(
            "skipped_segments", []
        )
    )

    failed = len(
        diagnostics.get(
            "failed_segments", []
        )
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Segments",
        total
    )

    col2.metric(
        "Successful",
        successful
    )

    col3.metric(
        "Skipped",
        skipped
    )

    col4.metric(
        "Failed",
        failed
    )

    st.write(
        "**OCR Status:**",
        diagnostics.get(
            "status", "unknown"
        ).upper()
    )

    st.divider()

    # ======================================
    # EXTRACTED AND TRANSLATED TEXT
    # ======================================

    original_col, translated_col = st.columns(2)

    with original_col:

        st.subheader("Extracted Text")

        st.text_area(
            "Original language (cleaned)",
            value=result["text"],
            height=350,
            disabled=True
        )

    with translated_col:

        st.subheader("English Translation")

        st.text_area(
            "Translated text",
            value=result["en"] or "",
            height=350,
            disabled=True
        )

    st.divider()

    # ======================================
    # FINAL JSON
    # ======================================

    st.subheader("JSON Output")

    st.json(result)

    st.download_button(
        label="Download JSON",
        data=json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        ).encode("utf-8"),
        file_name=(
            f"{Path(result['image']).stem}"
            "_translated.json"
        ),
        mime="application/json",
        width="stretch"
    )

    # ======================================
    # PROCESSING DIAGNOSTICS
    # ======================================

    with st.expander(
        "View OCR Diagnostics"
    ):

        st.json(diagnostics)

        st.download_button(
            label="Download OCR Summary",
            data=json.dumps(
                diagnostics,
                ensure_ascii=False,
                indent=4
            ).encode("utf-8"),
            file_name=(
                f"{Path(result['image']).stem}"
                "_ocr_summary.json"
            ),
            mime="application/json",
            width="stretch"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Multilingual OCR & Translation | "
    "Local text detection and remote inference"
)
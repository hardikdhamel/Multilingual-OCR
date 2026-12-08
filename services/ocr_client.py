
import time
import mimetypes
import requests

from pathlib import Path

from config import (
    NGROK_URL,
    API_KEY,
    CONNECTION_TIMEOUT,
    REQUEST_TIMEOUT,
    validate_config
)


# ==========================================
# OCR EXCEPTIONS
# ==========================================

class OCRServiceError(RuntimeError):
    pass


class OCRServiceUnavailable(OCRServiceError):
    pass


class OCRTimeoutError(OCRServiceError):
    pass


class OCRAuthenticationError(OCRServiceError):
    pass


class OCRResponseError(OCRServiceError):
    pass


class OCREmptyTextError(OCRServiceError):
    pass


# ==========================================
# EXTRACT TEXT FROM OCR RESPONSE
# ==========================================


# ==========================================
# EXTRACT TEXT FROM OCR RESPONSE
# ==========================================

def extract_ocr_text(result: dict) -> str:

    if not isinstance(result, dict):

        raise OCRResponseError(
            "Invalid OCR response structure."
        )

    supported_fields = {
        "markdown",
        "blocks",
        "text"
    }

    if not supported_fields.intersection(result):

        raise OCRResponseError(
            "OCR response contains no recognized text fields."
        )

    # Validate direct text fields.

    for field in ("markdown", "text"):

        if field in result:

            value = result[field]

            if (
                value is not None
                and not isinstance(value, str)
            ):

                raise OCRResponseError(
                    f"Invalid OCR field: {field}"
                )

    # Priority 1: Markdown.

    markdown = result.get("markdown") or ""

    if markdown.strip():

        return markdown

    # Priority 2: Text blocks.

    blocks = result.get("blocks")

    if blocks is not None:

        if not isinstance(blocks, list):

            raise OCRResponseError(
                "Invalid OCR blocks structure."
            )

        texts = []

        for block in blocks:

            if not isinstance(block, dict):

                raise OCRResponseError(
                    "Invalid OCR block."
                )

            block_text = block.get("text")

            if block_text is None:

                continue

            if not isinstance(block_text, str):

                raise OCRResponseError(
                    "Invalid OCR block text."
                )

            if block_text.strip():

                texts.append(block_text)

        if texts:

            return "\n\n".join(texts)

    # Priority 3: Direct text.

    text = result.get("text") or ""

    if text.strip():

        return text

    # Valid response, but no extracted text.

    raise OCREmptyTextError(
        "OCR completed but no text was extracted."
    )


# ==========================================
# REMOTE OCR INFERENCE
# ==========================================

def extract_remote(image_path: Path) -> str:

    validate_config()

    mime_type, _ = mimetypes.guess_type(
        str(image_path)
    )

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "ngrok-skip-browser-warning": "true"
    }

    endpoint = f"{NGROK_URL}/hf/ocr"

    print("\nSending image to remote OCR service...")
    print("Image:", image_path.name)

    try:

        with open(image_path, "rb") as image_file:

            files = {
                "file": (
                    image_path.name,
                    image_file,
                    mime_type or "application/octet-stream"
                )
            }

            response = requests.post(
                endpoint,
                files=files,
                headers=headers,
                timeout=(
                    CONNECTION_TIMEOUT,
                    REQUEST_TIMEOUT
                )
            )

    except requests.exceptions.Timeout as error:

        raise OCRTimeoutError(
            "Remote OCR request timed out. "
            "Please check Google Colab and model status."
        ) from error

    except requests.exceptions.ConnectionError as error:

        raise OCRServiceUnavailable(
            "Unable to connect to the remote OCR service. "
            "Please check Google Colab and ngrok."
        ) from error

    except requests.exceptions.RequestException as error:

        raise OCRServiceError(
            "Remote OCR request failed."
        ) from error

    print("Remote OCR status:", response.status_code)

    # --------------------------------------
    # AUTHENTICATION ERRORS
    # --------------------------------------

    if response.status_code in (401, 403):

        raise OCRAuthenticationError(
            "Remote OCR authentication failed. "
            "Please check your API_KEY."
        )

    # --------------------------------------
    # SERVICE UNAVAILABLE
    # --------------------------------------

    if response.status_code in (502, 503, 504):

        raise OCRServiceUnavailable(
            "Remote OCR service is unavailable. "
            "Please check Google Colab and ngrok."
        )

    # --------------------------------------
    # ENDPOINT ERROR
    # --------------------------------------

    if response.status_code == 404:

        raise OCRServiceUnavailable(
            "Remote OCR endpoint was not found. "
            "Please check the ngrok URL and /hf/ocr endpoint."
        )

    # --------------------------------------
    # OTHER HTTP ERRORS
    # --------------------------------------

    if not response.ok:

        raise OCRServiceError(
            f"Remote OCR failed with HTTP status "
            f"{response.status_code}."
        )

    # --------------------------------------
    # VALIDATE JSON RESPONSE
    # --------------------------------------

    try:

        result = response.json()

    except ValueError as error:

        raise OCRResponseError(
            "Remote OCR returned an invalid JSON response. "
            "Please check the remote service."
        ) from error

    # --------------------------------------
    # EXTRACT AND VALIDATE OCR TEXT
    # --------------------------------------
    
    try:

        text = extract_ocr_text(result)

    except OCREmptyTextError:

        print("OCR Result: No Text")
        return ""

    print("OCR Result: Text extracted successfully")

    return text


# ==========================================
# MAIN OCR FUNCTION
# ==========================================

def extract_text(image_path: str) -> dict:

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if image_path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png", ".webp"
    }:

        raise ValueError(
            "Unsupported image format."
        )

    validate_config()

    start_time = time.perf_counter()

    print("\n" + "=" * 60)
    print("INDIC-OCR INFERENCE")
    print("=" * 60)

    print("Input image:", image_path.name)
    print("Execution mode: REMOTE ONLY")

    # Remote inference only.
    # No local model and no CPU fallback.

    text = extract_remote(image_path)

    elapsed_time = time.perf_counter() - start_time

    print("\n========== EXTRACTED TEXT ==========")
    print(text)

    print("\nExecution mode: REMOTE")

    print(
        f"Processing time: {elapsed_time:.2f} seconds"
    )

    print("=" * 60)

    return {
        "image": image_path.name,
        "text": text
    }

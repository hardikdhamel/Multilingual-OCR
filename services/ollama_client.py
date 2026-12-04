
import json
import time
import requests

from config import (
    NGROK_URL,
    API_KEY,
    OLLAMA_MODEL,
    CONNECTION_TIMEOUT,
    REQUEST_TIMEOUT,
    validate_config
)

from prompts.translation_prompt import (
    SYSTEM_PROMPT,
    SUPPORTED_CODES,
    RESPONSE_SCHEMA
)


# ==========================================
# TRANSLATION EXCEPTIONS
# ==========================================

class TranslationServiceError(RuntimeError):
    pass


class TranslationServiceUnavailable(TranslationServiceError):
    pass


class TranslationTimeoutError(TranslationServiceError):
    pass


class TranslationAuthenticationError(TranslationServiceError):
    pass


class TranslationResponseError(TranslationServiceError):
    pass


# ==========================================
# BUILD REQUEST PAYLOAD
# ==========================================

def build_payload(text: str):

    return {
        "model": OLLAMA_MODEL,

        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"text": text},
                    ensure_ascii=False
                )
            }
        ],

        "format": RESPONSE_SCHEMA,

        "stream": False,

        "keep_alive": "10m",

        "options": {
            "temperature": 0,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
            "num_ctx": 16384,
            "num_predict": 4096
        }
    }


# ==========================================
# VALIDATE MODEL RESPONSE
# ==========================================

def validate_response(api_result: dict):

    if not isinstance(api_result, dict):

        raise TranslationResponseError(
            "Invalid model response structure."
        )

    if api_result.get("error"):

        raise TranslationResponseError(
            str(api_result["error"])
        )

    if api_result.get("done_reason") == "length":

        raise TranslationResponseError(
            "Model reached its output token limit."
        )

    if api_result.get("done") is False:

        raise TranslationResponseError(
            "Model returned an incomplete response."
        )

    # Extract structured JSON
    try:

        content = api_result["message"]["content"]

        result = json.loads(content)

    except (KeyError, TypeError, ValueError) as error:

        raise TranslationResponseError(
            "Model returned invalid JSON content."
        ) from error

    expected_fields = {
        "lang",
        "lang_code",
        "en"
    }

    if not isinstance(result, dict):

        raise TranslationResponseError(
            "Invalid translation response."
        )

    if set(result.keys()) != expected_fields:

        raise TranslationResponseError(
            "Unexpected translation response structure."
        )

    # Validate language codes
    if result["lang"] not in SUPPORTED_CODES:

        raise TranslationResponseError(
            "Invalid detected language code."
        )

    if result["lang_code"] not in SUPPORTED_CODES:

        raise TranslationResponseError(
            "Invalid language code."
        )

    if result["lang"] != result["lang_code"]:

        raise TranslationResponseError(
            "Language codes do not match."
        )

    # Validate English translation
    if result["en"] is not None:

        if not isinstance(result["en"], str):

            raise TranslationResponseError(
                "Invalid English translation format."
            )

        if not result["en"].strip():

            raise TranslationResponseError(
                "Empty English translation."
            )

    return result


# ==========================================
# SEND REMOTE INFERENCE REQUEST
# ==========================================

def send_request(text: str):

    validate_config()

    payload = build_payload(text)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
        "ngrok-skip-browser-warning": "true"
    }

    endpoint = f"{NGROK_URL}/api/chat"

    try:

        response = requests.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=(
                CONNECTION_TIMEOUT,
                REQUEST_TIMEOUT
            )
        )

    except requests.exceptions.Timeout as error:

        raise TranslationTimeoutError(
            "Remote translation request timed out. "
            "Please check Google Colab and model status."
        ) from error

    except requests.exceptions.ConnectionError as error:

        raise TranslationServiceUnavailable(
            "Unable to connect to the remote translation "
            "service. Please check Google Colab and ngrok."
        ) from error

    except requests.exceptions.RequestException as error:

        raise TranslationServiceError(
            "Remote translation request failed."
        ) from error

    print("Ollama status:", response.status_code)

    # --------------------------------------
    # AUTHENTICATION ERROR
    # --------------------------------------

    if response.status_code in (401, 403):

        raise TranslationAuthenticationError(
            "Remote translation authentication failed. "
            "Please check your API_KEY."
        )

    # --------------------------------------
    # SERVICE UNAVAILABLE
    # --------------------------------------

    if response.status_code in (502, 503, 504):

        raise TranslationServiceUnavailable(
            "Remote translation service is unavailable. "
            "Please check Google Colab and ngrok."
        )

    # --------------------------------------
    # ENDPOINT ERROR
    # --------------------------------------

    if response.status_code == 404:

        raise TranslationServiceUnavailable(
            "Remote translation endpoint was not found. "
            "Please check the ngrok URL and /api/chat endpoint."
        )

    # --------------------------------------
    # OTHER HTTP ERRORS
    # --------------------------------------

    if not response.ok:

        raise TranslationServiceError(
            f"Remote translation failed with HTTP status "
            f"{response.status_code}."
        )

    # --------------------------------------
    # PARSE RESPONSE
    # --------------------------------------

    try:

        api_result = response.json()

    except ValueError as error:

        raise TranslationResponseError(
            "Remote translation returned invalid JSON."
        ) from error

    result = validate_response(api_result)

    print(
        "\n========== OLLAMA RESPONSE =========="
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        )
    )

    print(
        "\nInput tokens:",
        api_result.get("prompt_eval_count", "N/A")
    )

    print(
        "Generated tokens:",
        api_result.get("eval_count", "N/A")
    )

    print("=" * 60)

    return result


# ==========================================
# REMOTE INFERENCE
# ==========================================

def translate_remote(text: str):

    return send_request(text)


# ==========================================
# LANGUAGE DETECTION & TRANSLATION
# ==========================================

def detect_and_translate(text: str) -> dict:

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Input text is empty or invalid."
        )

    validate_config()

    start_time = time.perf_counter()

    print("\n" + "=" * 60)
    print("LANGUAGE DETECTION & TRANSLATION")
    print("=" * 60)

    print("Model:", OLLAMA_MODEL)
    print("Input characters:", len(text))
    print("Execution mode: REMOTE ONLY")

    # Remote inference only.
    # No local inference or CPU fallback.

    result = translate_remote(text)

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\nExecution mode: REMOTE")

    print(
        f"Inference time: {elapsed_time:.2f} seconds"
    )

    print("=" * 60)

    return result

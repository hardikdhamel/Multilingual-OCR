
import os

from pathlib import Path
from dotenv import load_dotenv


# ==========================================
# BASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


# ==========================================
# REMOTE CONFIGURATION
# ==========================================

NGROK_URL = os.getenv("NGROK_URL", "").strip().rstrip("/")
API_KEY = os.getenv("API_KEY", "").strip()


# ==========================================
# MODEL CONFIGURATION
# ==========================================

OCR_MODEL = "bodhan-ai/indic-ocr"
OLLAMA_MODEL = "qwen3-vl:8b-instruct"


# ==========================================
# REQUEST CONFIGURATION
# ==========================================

CONNECTION_TIMEOUT = 10
REQUEST_TIMEOUT = 600


# ==========================================
# OUTPUT CONFIGURATION
# ==========================================

OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# VALIDATE CONFIGURATION
# ==========================================

def validate_config(require_urls=True):

    if not NGROK_URL:
        raise ValueError(
            "NGROK_URL is not configured in .env."
        )

    if not NGROK_URL.startswith(
        ("http://", "https://")
    ):
        raise ValueError(
            "Invalid NGROK_URL."
        )

    if not API_KEY:
        raise ValueError(
            "API_KEY is not configured in .env."
        )

    return True


# ==========================================
# LAYOUT SEGMENTATION CONFIGURATION
# ==========================================

ENABLE_LAYOUT_SEGMENTATION = True
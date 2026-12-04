# Multilingual OCR & Translation

An AI-powered multilingual OCR system designed to extract text from Indian-language images, identify the language and translate extracted content into English.

## Features

- Multilingual text extraction
- Image preprocessing
- Image segmentation
- Text presence detection
- Remote OCR inference
- Local CPU fallback
- OCR hallucination detection
- Text normalization and cleaning
- Automatic language detection
- English translation
- Structured JSON output
- OCR diagnostics and execution reports

## Technology Stack

- Python
- FastAPI
- OpenCV
- EasyOCR
- PyTorch
- Hugging Face
- Indic-OCR
- Google Colab
- Ngrok

## Installation

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure the required environment variables.

## Project Status

Currently under active development.

Upcoming improvements include layout-aware segmentation, table row extraction, reading-order correction and further OCR accuracy optimization.
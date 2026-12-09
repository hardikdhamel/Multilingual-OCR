Multilingual OCR & Translation – AI-Powered Document Processing
Multilingual OCR & Translation extracts text from Indian-language images, identifies the source language and translates the extracted content into English. It combines layout-aware image segmentation, OCR and LLM-based translation to process documents with complex text arrangements.
Architecture · Workflow · Run Locally · Output
---
Overview
The system is designed to process:
Indian-language newspapers and articles.
Single-column and multi-column documents.
Images containing headings, paragraphs and mixed text regions.
Images containing both text and non-text elements.
Input: JPG, JPEG, PNG or WebP image.  
Output: Extracted source text, detected language and English translation in JSON format.
Features
Document Processing
Layout-aware segmentation with text bounding box, column and gutter detection.
Text line and block grouping to preserve related content and multi-line headings.
Reading order assignment for left-to-right document layouts.
Layout validation and intermediate visualization generation.
Image preprocessing for individual OCR regions.
Text presence detection to skip non-text segments before OCR.
OCR and Text Processing
Multilingual OCR using Indic-OCR.
Remote OCR inference through Google Colab and ngrok.
Local CPU fallback for OCR when remote inference fails.
Empty response handling and segment-level failure tracking.
Hallucination and repetition detection with diagnostic warnings.
Text normalization and cleaning while preserving meaningful content and mathematical expressions.
Combined OCR output assembled in the assigned reading order.
Language Detection and Translation
Automatic language identification and standardized language codes.
Contextual English translation using a remote LLM.
Structured response validation and preservation of source text in Python.
FastAPI backend for image processing and structured JSON responses.
Execution reports containing processing times, intermediate results and validation findings.
System Architecture
```text
                         USER / API CLIENT
                                |
                                v
                         FastAPI Backend
                                |
                                v
                       Processing Pipeline
                                |
                                v
                    Advanced Layout Segmentation
                                |
                                v
                  Segment Preprocessing & Text Gate
                                |
                         Text present?
                         /           \
                       No             Yes
                       |               |
                  Skip segment         v
                                  OCR Client
                                       |
                           +-----------+-----------+
                           |                       |
                           v                       v
                    Remote Indic-OCR         Local CPU OCR
                    (Colab / ngrok)           (fallback)
                           |                       |
                           +-----------+-----------+
                                       |
                                       v
                         Hallucination Analysis
                         Text Cleaning & Combining
                                       |
                                       v
                              Translation Client
                                       |
                                       v
                           Remote LLM (Colab / ngrok)
                                       |
                                       v
                              JSON Validation
                                       |
                                       v
                               Final Response
```
How It Works
A user uploads an image through the FastAPI backend.
The pipeline detects text boxes and analyzes the document layout.
Related text boxes are grouped into lines and blocks.
The system assigns reading order, validates the layout and crops individual segments.
Each segment is preprocessed and checked for text presence.
Text-containing segments are sent to the OCR service; non-text segments are skipped.
Extracted text is analyzed for hallucinations, normalized and cleaned.
Cleaned segment text is combined in reading order.
The translation service receives the complete cleaned text and returns language codes and English translation.
The pipeline validates the final JSON and saves the result with diagnostic reports.
Advanced Layout Segmentation
```text
                       Original Image
                             |
                             v
                     Text Box Detection
                             |
                             v
               Occupancy Mask & Layout Analysis
                             |
                             v
                 Column / Gutter / Region Detection
                             |
                             v
                      Text Line Grouping
                             |
                             v
                  Heading & Text Block Grouping
                             |
                             v
                     Reading Order Assignment
                             |
                             v
                       Layout Validation
                             |
                             v
                     Individual OCR Segments
```
Layout Modules
Module	Responsibility
`layout_detection.py`	Text boxes, occupancy mask, column gutters and region assignment
`layout_grouping.py`	Text lines, headings, blocks, child blocks and reading order
`layout_validation.py`	Grouping checks, reading order checks and visualization
`layout_segmentation.py`	Coordinates the layout workflow and saves segments
Segmentation Configuration
In `config.py`:
```python
ENABLE_LAYOUT_SEGMENTATION = True
```
`True` — use the advanced layout segmentation pipeline.
`False` — use the previous segmentation implementation.
The `generate_segments()` function in `utils/segmentation.py` selects the implementation. The current reading direction is left-to-right; right-to-left support is planned.
OCR and Text Quality Control
Condition	Pipeline behavior
No text detected	Skip the segment
Remote OCR failure	Use the configured local OCR fallback
Empty OCR response	Record the failed segment
Suspicious repeated text	Flag for review; avoid removing genuine content blindly
Suspicious formula or symbol sequence	Record diagnostic findings
Valid mathematical expression	Preserve the expression
Incomplete OCR job	Reject unfinished input before translation
Partial OCR result	Translate available text with a warning where permitted
Invalid translation response	Raise a validation error
Technology Stack
Backend
Python
FastAPI
Uvicorn
Requests
python-dotenv
Image Processing and OCR
OpenCV
NumPy
EasyOCR (text detection)
PyTorch
Hugging Face Transformers
Indic-OCR (`bodhan-ai/indic-ocr`)
Language Detection and Translation
Ollama
Remote LLM configured through `OLLAMA_MODEL`
Prompt-based language identification
JSON response schema validation
Infrastructure and Development
Google Colab – remote model inference
ngrok – remote service access
VS Code – local development
Swagger UI / Postman – API testing
Git and GitHub – version control
Project Structure
```text
Multilingual/
│
├── layout_modules/
│   ├── __init__.py
│   ├── layout_detection.py
│   ├── layout_grouping.py
│   ├── layout_validation.py
│   └── layout_segmentation.py
│
├── services/
│   ├── ocr_client.py
│   ├── ollama_client.py
│   └── pipeline.py
│
├── utils/
│   ├── segmentation.py
│   ├── preprocessing.py
│   ├── text_presence.py
│   ├── hallucination_detector.py
│   ├── text_normalizer.py
│   └── json_handler.py
│
├── prompts/
│   └── translation_prompt.py
│
├── colab/                    # Remote inference setup
├── test/                     # Independent component tests
├── output/                   # Generated processing results
│
├── app.py                    # FastAPI application
├── config.py                 # Project configuration
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```
Run Locally
Prerequisites
Python and a compatible virtual environment.
Dependencies listed in `requirements.txt`.
Google Colab session with the remote OCR and translation services running.
Valid ngrok URL and API key.
1. Open the project
Open the repository directory in VS Code and start a terminal.
2. Create and activate a virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
3. Install dependencies
```powershell
python -m pip install -r requirements.txt
```
4. Configure the environment
```powershell
Copy-Item .env.example .env
```
Set the required values in `.env`:
```env
NGROK_URL=https://your-ngrok-url
API_KEY=your_api_key
```
5. Start remote inference
Open the project's Colab inference setup.
Load the OCR and translation models.
Start the remote services and ngrok tunnel.
Update `NGROK_URL` if the tunnel address changes.
6. Start the FastAPI backend
From the project root:
```powershell
uvicorn app:app --reload
```
Component	Local URL
Backend	http://127.0.0.1:8000
Interactive API documentation	http://127.0.0.1:8000/docs
Open `/docs`, select the image upload operation, upload a supported image and execute the request. The running API documentation provides the actual route and request schema.
Model Configuration
Setting	Current value
OCR model	`bodhan-ai/indic-ocr`
Translation model	`OLLAMA_MODEL` in `config.py`
Connection timeout	10 seconds
Request timeout	600 seconds
Translation temperature	0
Repeat penalty	1.1
Repeat last N	64
Context window	16,384 tokens
Maximum generated tokens	4,096
Translation uses remote inference only. The OCR fallback does not provide a local translation fallback.
Supported Languages
The translation response schema accepts the following language codes. Recognition quality and OCR coverage may vary by language and image quality.
Language	Code	Language	Code
Assamese	`as`	Bengali	`bn`
Bodo	`brx`	Dogri	`doi`
Gujarati	`gu`	Hindi	`hi`
Kannada	`kn`	Kashmiri	`ks`
Konkani	`kok`	Maithili	`mai`
Malayalam	`ml`	Manipuri	`mni`
Marathi	`mr`	Nepali	`ne`
Odia	`or`	Punjabi	`pa`
Sanskrit	`sa`	Santali	`sat`
Sindhi	`sd`	Tamil	`ta`
Telugu	`te`	Urdu	`ur`
English	`en`	Undetermined	`und`
Example Output
Illustrative response for a Gujarati image:
```json
{
    "image": "sample.png",
    "lang": "gu",
    "lang_code": "gu",
    "text": "અમારી કંપનીમાં આપનું સ્વાગત છે.",
    "en": "Welcome to our company."
}
```
Field	Description
`image`	Original image filename
`lang`	Detected language code
`lang_code`	Standardized language code
`text`	Combined cleaned OCR text
`en`	English translation
The translation model receives only the cleaned source text and returns `lang`, `lang_code` and `en`. Python retains the original image filename and source text.
Generated Output Files
```text
output/
└── image_name_timestamp/
    ├── original/
    ├── layout/                       # Layout preview images
    ├── segments/
    │   ├── segment_001.png
    │   └── segmentation.json
    ├── ocr_prepared/
    ├── layout_analysis.json
    ├── layout_regions.json
    ├── column_analysis.json
    ├── text_boxes.json
    ├── text_lines.json
    ├── text_blocks.json
    ├── grouping_decisions.json
    ├── block_validation.json
    ├── reading_order.json
    ├── reading_order_validation.json
    ├── text_presence_report.json
    ├── filtered_ocr_output.json
    ├── cleaned_ocr_output.json
    ├── filtered_cleaning_report.json
    ├── hallucination_report.json
    ├── ocr_diagnostics.json
    ├── combined_ocr.json
    ├── cleaned_ocr.json
    ├── cleaning_report.json
    ├── validation_report.json
    └── final_result.json
```
Debugging Guide
What to inspect	File or directory
Detected regions and visual reading order	`layout/`
Segment boundaries and order	`segments/segmentation.json`
Grouping decisions	`grouping_decisions.json`
Reading order checks	`reading_order_validation.json`
Skipped text regions	`text_presence_report.json`
Raw segment OCR	`filtered_ocr_output.json`
Cleaning changes and warnings	`filtered_cleaning_report.json`
Suspected hallucinations	`hallucination_report.json`
Failures and execution times	`ocr_diagnostics.json`
Combined raw source	`combined_ocr.json`
Translation input	`cleaned_ocr.json`
Final validation	`validation_report.json`
Final response	`final_result.json`
Testing
Independent scripts in `test/` allow individual components to be evaluated without repeatedly running the entire pipeline.
Layout segmentation and reading order.
Text presence detection and filtered OCR.
Small-image and short-text OCR.
Text cleaning and hallucination analysis.
Experimental translation prompt comparison using existing cleaned JSON.
Experimental translation changes are not integrated into the production pipeline.
Security
Keep `.env`, API keys and remote service credentials out of Git.
Do not commit private documents or generated OCR outputs.
Use HTTPS for remote inference requests.
Review notebook outputs for credentials before sharing.
Current Scope and Future Improvements
The main pipeline is integrated and under active development. Layout and translation quality still vary with document complexity and OCR quality.
[x] Advanced layout segmentation and modular architecture
[x] Text presence filtering and segment-wise OCR
[x] Hallucination analysis and text cleaning
[x] Language detection, translation and structured JSON
[x] Layout previews and diagnostic reports
[ ] More reliable reading order for nested and mixed layouts
[ ] Borderless table and small-text recognition improvements
[ ] Right-to-left reading order
[ ] Whole-text multilingual verification and English-only bypass
[ ] Translation accuracy optimization and evaluation
[ ] Production deployment
---
Multilingual OCR & Translation – From document images to structured multilingual text and English translation.
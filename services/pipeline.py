import json
import time
from pathlib import Path

from config import validate_config
from services.ocr_client import extract_text, OCREmptyTextError
from services.ollama_client import detect_and_translate, TranslationResponseError
from utils.segmentation import load_image, segment_image, save_segments
from utils.preprocessing import prepare_ocr_image
from utils.text_normalizer import clean_text
from utils.json_handler import (
    create_output_directory, load_input_json, save_raw_ocr,
    save_cleaned_ocr, save_cleaning_report, save_ocr_diagnostics,
    validate_final_result, save_json,
)


def process_segments(image_path, segments_dir, output_dir):
    metadata = json.loads((segments_dir / 'segmentation.json').read_text(encoding='utf-8'))
    segments = sorted(metadata['segments'], key=lambda item: item['reading_order'])
    if not segments:
        raise ValueError('No image segments generated.')
    texts = []
    failed = []
    diagnostics = {'image': image_path.name, 'segments': []}
    total = len(segments)

    def persist(status):
        save_raw_ocr({
            'image': image_path.name, 'status': status,
            'total_segments': total, 'successful_segments': len(texts),
            'failed_segments': failed,
            'pending_segments': total - len(diagnostics['segments']),
            'text': '\n\n'.join(texts),
        }, output_dir)
        diagnostics['status'] = status
        save_ocr_diagnostics(diagnostics, output_dir)

    persist('incomplete')
    for index, segment in enumerate(segments, 1):
        filename = segment['filename']
        entry = {'segment': filename, 'reading_order': segment['reading_order']}
        started = time.perf_counter()
        print(f'\nOCR segment {index}/{total}: {filename}')
        try:
            prepared, info = prepare_ocr_image(segments_dir / filename, output_dir / 'ocr_prepared')
            entry['preparation'] = info
            remote_started = time.perf_counter()
            try:
                result = extract_text(str(prepared))
            finally:
                entry['ocr_seconds'] = round(time.perf_counter() - remote_started, 3)
            text = result['text']
            if not text.strip():
                raise OCREmptyTextError('No text extracted from segment.')
            texts.append(text)
            entry.update(status='success', character_count=len(text), text=text)
        except OCREmptyTextError as error:
            failed.append(filename)
            entry.update(status='empty', error=str(error))
        except Exception as error:
            failed.append(filename)
            entry.update(status='failed', error=str(error), error_type=type(error).__name__)
            entry['elapsed_seconds'] = round(time.perf_counter() - started, 3)
            diagnostics['segments'].append(entry)
            persist('failed')
            raise RuntimeError(f'OCR failed at {filename}: {error}. Diagnostics: {output_dir}') from error
        entry['elapsed_seconds'] = round(time.perf_counter() - started, 3)
        diagnostics['segments'].append(entry)
        persist('incomplete')
    if not texts:
        persist('failed')
        raise RuntimeError(f'OCR failed: No text extracted from any segment. Diagnostics: {output_dir}')
    persist('partial' if failed else 'complete')
    return '\n\n'.join(texts)


def process_json(json_path: str, output_dir=None) -> dict:
    validate_config()
    input_data = load_input_json(json_path)
    status = input_data.get('status', 'unknown')
    if status in {'failed', 'incomplete'} or input_data.get('pending_segments', 0) > 0:
        raise ValueError('OCR failed or has not finished.')
    if status == 'partial':
        print('Warning: Translating available text; some segments returned no text.')
    output_dir = Path(output_dir) if output_dir is not None else create_output_directory(input_data['image'])
    raw = input_data['text']
    if Path(json_path).resolve() != (output_dir / 'combined_ocr.json').resolve():
        save_raw_ocr(input_data, output_dir)
    cleaned, changes, warnings = clean_text(raw)
    save_cleaned_ocr(input_data['image'], cleaned, output_dir, status=status)
    save_cleaning_report(input_data['image'], raw, cleaned, changes, warnings, output_dir, status=status)
    if not cleaned.strip():
        raise ValueError(f'No text remains after cleaning. Diagnostics: {output_dir}')
    model_result = detect_and_translate(cleaned)
    if model_result['en'] is None:
        raise TranslationResponseError(f'No reliable English translation returned. Diagnostics: {output_dir}')
    final = validate_final_result({
        'image': input_data['image'], 'lang': model_result['lang'],
        'lang_code': model_result['lang_code'], 'text': cleaned,
        'en': model_result['en'],
    })
    save_json(final, json_path, output_dir=output_dir)
    return final


def process_image(image_path: str, *, return_diagnostics=False) -> dict:
    validate_config()
    started = time.perf_counter()
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f'Image not found: {image_path}')
    if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
        raise ValueError('Unsupported image format.')
    output_dir = create_output_directory(image_path)
    print(f'Output directory: {output_dir}')
    print('[1/4] Segmenting image...')
    image = load_image(image_path)
    regions, analysis = segment_image(image)
    segments_dir = save_segments(image, regions, image_path, analysis, output_dir / 'segments')
    print('[2/4] Preparing segments and extracting text remotely...')
    process_segments(image_path, segments_dir, output_dir)
    print('[3/4] Cleaning text and translating remotely...')
    result = process_json(str(output_dir / 'combined_ocr.json'), output_dir=output_dir)
    print(f'[4/4] Complete in {time.perf_counter() - started:.2f}s')
    if return_diagnostics:
        return result, load_input_json(output_dir / 'combined_ocr.json')
    return result

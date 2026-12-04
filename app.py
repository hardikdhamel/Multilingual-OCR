import json
import time
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image
from config import NGROK_URL, OCR_MODEL, OLLAMA_MODEL, validate_config
from services.pipeline import process_image

st.set_page_config(page_title='Multilingual OCR', page_icon='📄', layout='wide')
for key, default in [('result', None), ('ocr_warning', None), ('processing_time', None), ('uploader_key', 0)]:
    if key not in st.session_state:
        st.session_state[key] = default


def clear_result():
    st.session_state.result = None
    st.session_state.ocr_warning = None
    st.session_state.processing_time = None


def reset_application():
    clear_result()
    st.session_state.uploader_key += 1


try:
    validate_config()
    config_error = None
except ValueError as error:
    config_error = str(error)

with st.sidebar:
    st.header('Model Configuration')
    st.subheader('Inference Strategy')
    st.info('Remote only — Google Colab')
    st.caption('Both model services must be available.')
    st.divider()
    st.subheader('OCR Model')
    st.code(OCR_MODEL)
    st.divider()
    st.subheader('Translation Model')
    st.code(OLLAMA_MODEL)
    st.divider()
    st.subheader('Runtime Configuration')
    st.write('**Ngrok:**', 'Configured' if NGROK_URL else 'Not configured')
    st.caption('Configuration does not confirm service availability.')
    if config_error:
        st.error(config_error)
    st.divider()
    st.button('Reset Application', on_click=reset_application, width='stretch')

st.title('Multilingual OCR & Translation')
st.caption('Extract text from Indian language images, detect the language and translate into English.')
st.divider()
uploaded_file = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png', 'webp'],
    key=f'image_uploader_{st.session_state.uploader_key}', on_change=clear_result)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image.load()
        image_name = Path(uploaded_file.name.replace('\\', '/')).name
        preview_col, details_col = st.columns([2, 1])
        with preview_col:
            st.subheader('Image Preview')
            st.image(image, width='stretch')
        with details_col:
            st.subheader('Image Details')
            st.write('**Filename:**', image_name)
            st.write('**Format:**', image.format)
            st.write('**Dimensions:**', f'{image.width} × {image.height}')
            st.write('**Size:**', f'{uploaded_file.size / 1024:.2f} KB')
        st.divider()
        if st.button('Extract & Translate', type='primary', width='stretch', disabled=bool(config_error)):
            clear_result()
            started = time.perf_counter()
            try:
                with st.spinner('Segmenting image, extracting text, cleaning and translating. Please wait...'):
                    with tempfile.TemporaryDirectory() as temp_dir:
                        temp_path = Path(temp_dir) / image_name
                        temp_path.write_bytes(uploaded_file.getvalue())
                        result, diagnostics = process_image(str(temp_path), return_diagnostics=True)
                    st.session_state.result = result
                    st.session_state.processing_time = time.perf_counter() - started
                if diagnostics.get('status') == 'partial':
                    failed = len(diagnostics['failed_segments'])
                    total = diagnostics['total_segments']
                    st.session_state.ocr_warning = (
                        f'Partial OCR: {failed} of {total} segments returned no text. '
                        'Translation covers available text only; some content may be missing.'
                    )
                else:
                    st.success('OCR and translation completed successfully!')
            except Exception as error:
                st.error('OCR and translation processing failed.')
                with st.expander('View error details', expanded=True):
                    st.code(str(error), language='text')
    except Exception as error:
        st.error(f'Unable to read image: {error}')

if st.session_state.result is not None:
    result = st.session_state.result
    st.divider()
    st.header('Processing Results')
    if st.session_state.ocr_warning:
        st.warning(st.session_state.ocr_warning)
    col1, col2, col3 = st.columns(3)
    col1.metric('Detected Language', result['lang'])
    col2.metric('Language Code', result['lang_code'])
    col3.metric('Processing Time', f'{st.session_state.processing_time:.2f}s')
    st.divider()
    original_col, translated_col = st.columns(2)
    with original_col:
        st.subheader('Extracted Text')
        st.text_area('Original language (cleaned)', value=result['text'], height=350, disabled=True)
    with translated_col:
        st.subheader('English Translation')
        st.text_area('Translated text', value=result['en'] or '', height=350, disabled=True)
    st.divider()
    st.subheader('JSON Output')
    st.json(result)
    st.download_button('Download JSON', data=json.dumps(result, ensure_ascii=False, indent=4).encode('utf-8'),
        file_name=f"{Path(result['image']).stem}_translated.json", mime='application/json', width='stretch')

st.divider()
st.caption('Multilingual OCR & Translation | Remote inference through Google Colab')

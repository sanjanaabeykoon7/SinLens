import os
import io
import sys
import uuid
import numpy as np
from flask import Flask, render_template, request, jsonify
import pytesseract
import cv2
import fitz  # PyMuPDF
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

app = Flask(__name__)

# ---------- Printed model (Tesseract) config ----------
TESSERACT_CMD = os.environ.get('TESSERACT_CMD', r'D:\Program Files\Tesseract-OCR\tesseract.exe')
TESSDATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'tessdata'))
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
PRINTED_MODEL_NAME = 'sin_sinlens_v4'

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------- Handwritten model (CRNN) config ----------
# The architecture, preprocessing, and decoding all live in the `sinlens`
# package. They used to be duplicated here, which meant any change to training
# preprocessing degraded serving silently instead of failing loudly.
HW_CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output',
                                 'checkpoints', 'handwritten')

# A handwritten page is ~30 CRNN forward passes and runs on CPU here, so a long
# PDF would hold the request open for minutes. Cap it and say so in the UI.
MAX_PDF_PAGES = int(os.environ.get('SINLENS_MAX_PDF_PAGES', '20'))

_recognizer = None


def load_handwritten_model():
    """Lazy-load the recognizer on the first handwritten request.

    Prefers a current-format checkpoint and falls back to the legacy one, so
    the app keeps working on the existing weights until retraining lands.
    """
    global _recognizer
    if _recognizer is not None:
        return _recognizer

    from sinlens import infer

    _recognizer = infer.load_best_available(HW_CHECKPOINT_DIR)
    if _recognizer is None:
        raise FileNotFoundError(
            f'no handwritten checkpoint found in {HW_CHECKPOINT_DIR}')
    app.logger.info('loaded handwritten recognizer (%s format)', _recognizer.format)
    return _recognizer


def run_handwritten_ocr(pil_img):
    return load_handwritten_model().recognize(pil_img)


# ---------- Handwritten: full page and PDF ----------
# Layout analysis (deskew, line detection, over-wide line splitting) lives in
# `sinlens.segment`; `sinlens.page` joins it to the recogniser. See the note in
# sinlens/page.py on why an already-cropped line must NOT be routed through
# segmentation -- it measured five CER points worse.

def extract_handwritten_from_image(filepath, layout_mode='auto'):
    """Read a handwritten image: a cropped line, a full page, or let it decide."""
    from sinlens import page as hw_page

    recognizer = load_handwritten_model()
    if getattr(recognizer, 'format', None) != 'current':
        # The legacy checkpoint predates the page pipeline and truncates rather
        # than refusing, so segmentation would compound its errors.
        with Image.open(filepath) as pil_img:
            return run_handwritten_ocr(pil_img.copy()), 1, 'single line (legacy model)'

    with Image.open(filepath) as img:
        pil_img = img.copy()

    if layout_mode == 'line':
        result = hw_page.recognize_line(recognizer, pil_img)
    elif layout_mode == 'page':
        result = hw_page.recognize_page(recognizer, pil_img)
    else:
        result = hw_page.recognize_auto(recognizer, pil_img)
    return result.text, 1, result.summary()


def extract_handwritten_from_pdf(filepath, max_pages=MAX_PDF_PAGES):
    from sinlens import page as hw_page

    recognizer = load_handwritten_model()
    if getattr(recognizer, 'format', None) != 'current':
        raise RuntimeError('Handwritten PDF support needs the current model '
                           'checkpoint; only the legacy one was found.')

    text, results = hw_page.recognize_pdf(recognizer, filepath, max_pages=max_pages)
    lines = sum(r.n_lines for r in results)
    return text, len(results), f'{len(results)} pages, {lines} lines'


# ---------- Printed model (Tesseract) functions ----------
def preprocess_image(pil_img):
    """Binarization + noise reduction + upscaling."""
    img = np.array(pil_img.convert('RGB'))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    denoised = cv2.fastNlMeansDenoising(binary, h=30)
    return Image.fromarray(denoised)


def run_ocr(pil_img):
    config = f'--tessdata-dir {TESSDATA_DIR} --psm 6 --oem 1'
    return pytesseract.image_to_string(pil_img, lang=PRINTED_MODEL_NAME, config=config).strip()


def extract_printed_from_image(filepath):
    pil_img = Image.open(filepath)
    processed = preprocess_image(pil_img)
    text = run_ocr(processed)
    if not text:
        text = run_ocr(pil_img)
    return text, 1


def extract_printed_from_pdf(filepath):
    doc = fitz.open(filepath)
    all_text = []
    total_pages = len(doc)

    for page_num in range(total_pages):
        page = doc[page_num]
        mat = fitz.Matrix(300 / 72, 300 / 72)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_data = pix.tobytes("png")
        pil_img = Image.open(io.BytesIO(img_data))

        processed = preprocess_image(pil_img)
        text = run_ocr(processed)
        if not text:
            text = run_ocr(pil_img)

        if text:
            all_text.append(f"--- Page {page_num + 1} ---\n{text}")

    doc.close()
    return '\n\n'.join(all_text), total_pages


def handwritten_line_too_wide(filepath):
    """True if the image is too elongated even after the splitter has tried.

    Over-wide lines are now cut at their word gaps rather than refused, so this
    only fires for genuinely degenerate input -- a crop with no whitespace to
    cut at. The UI needs to say why instead of reporting 'no text detected'.
    """
    from sinlens.preprocess import IMG_HEIGHT, MAX_WIDTH

    recognizer = load_handwritten_model()
    if getattr(recognizer, 'format', None) != 'current':
        return False  # the legacy model truncates instead of refusing
    with Image.open(filepath) as im:
        w, h = im.size
    return h > 0 and round(w * (IMG_HEIGHT / h)) > MAX_WIDTH


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/extract', methods=['POST'])
def extract():
    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({'error': 'No file was uploaded.'}), 400

    mode = request.form.get('mode', 'printed')
    layout_mode = request.form.get('layout', 'auto')
    if layout_mode not in ('auto', 'line', 'page'):
        layout_mode = 'auto'

    file = request.files['image']
    filename = file.filename.lower()
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(filepath)

    detail = ''
    try:
        if mode == 'handwritten':
            if filename.endswith('.pdf'):
                text, pages, detail = extract_handwritten_from_pdf(filepath)
                file_type = 'pdf'
            else:
                text, pages, detail = extract_handwritten_from_image(filepath, layout_mode)
                file_type = 'image'
        else:
            if filename.endswith('.pdf'):
                text, pages = extract_printed_from_pdf(filepath)
                file_type = 'pdf'
            else:
                text, pages = extract_printed_from_image(filepath)
                file_type = 'image'

        if not text:
            if mode == 'handwritten' and handwritten_line_too_wide(filepath):
                return jsonify({'error': 'This line is too long to read even after '
                                         'splitting it at the word gaps. Crop it into '
                                         'shorter segments and try again.'}), 200
            return jsonify({'error': 'No Sinhala text could be detected in this file.'}), 200

        return jsonify({'text': text, 'file_type': file_type, 'pages': pages,
                        'mode': mode, 'detail': detail})

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == '__main__':
    app.run(debug=True)
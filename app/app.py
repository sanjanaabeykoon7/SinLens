import os
import io
import json
import sys
import uuid
import numpy as np
from flask import Flask, Response, render_template, request, jsonify, stream_with_context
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
PRINTED_MODEL_NAME = 'sin_sinlens_v5'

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

def extract_handwritten_from_image(filepath, layout_mode='auto', on_progress=None):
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
        result = hw_page.recognize_line(recognizer, pil_img, on_progress=on_progress)
    elif layout_mode == 'page':
        result = hw_page.recognize_page(recognizer, pil_img, on_progress=on_progress)
    else:
        result = hw_page.recognize_auto(recognizer, pil_img, on_progress=on_progress)
    return result.text, 1, result.summary()


def extract_handwritten_from_pdf(filepath, max_pages=MAX_PDF_PAGES, on_progress=None):
    from sinlens import page as hw_page

    recognizer = load_handwritten_model()
    if getattr(recognizer, 'format', None) != 'current':
        raise RuntimeError('Handwritten PDF support needs the current model '
                           'checkpoint; only the legacy one was found.')

    text, results = hw_page.recognize_pdf(recognizer, filepath, max_pages=max_pages,
                                          on_progress=on_progress)
    lines = sum(r.n_lines for r in results)
    return text, len(results), f'{len(results)} pages, {lines} lines'


# ---------- Printed model (Tesseract) functions ----------
# Median height of the ink components on a page, in pixels, that Tesseract reads
# best. Not a DPI: an upload carries no reliable DPI, and two scans at the same
# DPI can hold type of very different sizes. Measured on assembled pages of
# held-out test lines, corpus CER fell steadily from 18.70% (the old fixed 2x)
# to about 11% as this target rose, and flattened past 60.
TARGET_TEXT_PX = 60
MAX_UPSCALE = 4.0        # beyond this an image is being invented, not read
FALLBACK_UPSCALE = 2.0   # used only when the text size cannot be measured
MAX_MEGAPIXELS = 24.0    # Tesseract slows sharply on very large pages


def estimate_text_height(gray):
    """Median height of the text-sized ink blobs, or None if there are too few.

    Components far taller than a line (rules, borders, figures) and single-pixel
    specks are excluded, so the number describes the type on the page rather
    than the furniture around it.
    """
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return None
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    areas = stats[1:, cv2.CC_STAT_AREA]
    # The upper bound is half the image, not a small fraction of it: an upload
    # is often a single cropped line, where the glyphs *are* most of the height
    # and a page-shaped filter throws away every component there is. Rules and
    # borders still fail it, and on a page a handful of large blobs cannot move
    # a median taken over hundreds of glyphs.
    keep = (heights >= 3) & (heights <= gray.shape[0] * 0.5) & (areas >= 6)
    if keep.sum() < 8:
        return None
    return float(np.median(heights[keep]))


def preprocess_image(pil_img):
    """Scale to a readable text size, binarize adaptively, drop specks.

    Three deliberate choices, each replacing something that cost accuracy:

    * **Scale by the measured text height, not a fixed 2x.** The old blind
      doubling took a 90 DPI phone-sized page (~9px glyphs) to 18px, which is
      still too small for the LSTM to separate a Sinhala vowel sign from the
      letter under it -- and took an already-large 300 DPI scan past the size
      Tesseract works well at. Both directions cost errors.
    * **Adaptive threshold, not one global Otsu cut.** A single cut-off for a
      whole page loses thin strokes wherever the paper is a little darker.
      This is the same choice `sinlens.segment.binarize` makes for handwriting,
      and for the same reason.
    * **Speck removal instead of `fastNlMeansDenoising(h=30)`.** That filter is
      built for photographic noise; on a binarized page it erodes exactly the
      hairlines Sinhala is made of. Dropping components smaller than a piece of
      a glyph removes real dirt and leaves the letters alone -- and it is
      faster.

    Measured on 6 assembled pages of held-out test lines: 18.70% CER -> 10.91%
    at full size, and 26.91% -> 18.73% on the same pages downscaled to ~90 DPI.
    """
    gray = np.array(pil_img.convert('L'))

    measured = estimate_text_height(gray)
    # Nothing measurable (a nearly blank image, or one big graphic): fall back
    # to the doubling this used to do unconditionally, rather than to nothing.
    scale = FALLBACK_UPSCALE if not measured else float(
        np.clip(TARGET_TEXT_PX / measured, 1.0, MAX_UPSCALE))
    megapixels = gray.shape[0] * gray.shape[1] * scale * scale / 1e6
    if megapixels > MAX_MEGAPIXELS:
        scale *= (MAX_MEGAPIXELS / megapixels) ** 0.5
    if scale > 1.02:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

    gray = cv2.medianBlur(gray, 3)          # JPEG ringing, not stroke detail

    block = max(15, int(2.5 * TARGET_TEXT_PX) | 1)      # cv2 wants an odd block
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, 12)

    # Speck removal, on the ink rather than the paper.
    ink = 255 - binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count > 1:
        min_area = max(4, int(0.02 * TARGET_TEXT_PX * TARGET_TEXT_PX))
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = True                       # label 0 is the background
        binary = 255 - np.where(keep[labels], ink, 0).astype(np.uint8)

    return Image.fromarray(binary)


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


def sinhala_charset():
    """The Sinhala characters the model can actually emit, for the marquee.

    Read from the frozen charset rather than hardcoded in the template, so the
    page cannot drift from what the network was trained to output.
    """
    from sinlens import charset as cs

    chars = [c for c in cs.load().chars if 0x0D80 <= ord(c) <= 0x0DFF]
    return chars


@app.route('/')
def index():
    chars = sinhala_charset()
    return render_template('index.html',
                           charset=chars,
                           charset_rev=list(reversed(chars)))


def read_request(req):
    """Validate an upload and save it. Returns (filepath, filename, mode, layout).

    Pulled out of the route because both /extract and /extract/stream need it,
    and the streaming one must finish with the request object *before* handing
    the work to a background thread.
    """
    if 'image' not in req.files or req.files['image'].filename == '':
        return None

    mode = req.form.get('mode', 'printed')
    layout_mode = req.form.get('layout', 'auto')
    if layout_mode not in ('auto', 'line', 'page'):
        layout_mode = 'auto'

    file = req.files['image']
    filename = file.filename.lower()
    filepath = os.path.join(UPLOAD_FOLDER, f'{uuid.uuid4().hex}_{file.filename}')
    file.save(filepath)
    return filepath, filename, mode, layout_mode


def run_extraction(filepath, filename, mode, layout_mode, on_progress=None):
    """The actual work, shared by both routes. Returns the response payload."""
    detail = ''
    if mode == 'handwritten':
        if filename.endswith('.pdf'):
            text, pages, detail = extract_handwritten_from_pdf(
                filepath, on_progress=on_progress)
            file_type = 'pdf'
        else:
            text, pages, detail = extract_handwritten_from_image(
                filepath, layout_mode, on_progress=on_progress)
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
            return {'error': 'This line is too long to read even after splitting it '
                             'at the word gaps. Crop it into shorter segments and '
                             'try again.'}
        return {'error': 'No Sinhala text could be detected in this file.'}

    return {'text': text, 'file_type': file_type, 'pages': pages,
            'mode': mode, 'detail': detail}


@app.route('/extract', methods=['POST'])
def extract():
    parsed = read_request(request)
    if parsed is None:
        return jsonify({'error': 'No file was uploaded.'}), 400
    filepath, filename, mode, layout_mode = parsed

    try:
        payload = run_extraction(filepath, filename, mode, layout_mode)
        return jsonify(payload), 200
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


# Progress stages, worded once here so the client only has to display them.
STAGE_MESSAGES = {
    'loading': 'Loading the recogniser…',
    'rendering': 'Rendering the PDF…',
    'segmenting': 'Deskewing and finding the lines…',
    'detected': 'Found the lines…',
    'reading': 'Reading the lines…',
}


@app.route('/extract/stream', methods=['POST'])
def extract_stream():
    """Same work as /extract, reported as newline-delimited JSON as it happens.

    The recognition runs on a worker thread and pushes events onto a queue; this
    request thread drains the queue and yields a JSON line per event. That
    inversion is necessary because a progress callback is called synchronously
    from inside the work and cannot itself yield.

    Once the first byte is sent the status code is fixed, so failures are
    reported as an `error` event rather than an HTTP error.
    """
    import queue
    import threading

    parsed = read_request(request)
    if parsed is None:
        return jsonify({'error': 'No file was uploaded.'}), 400
    filepath, filename, mode, layout_mode = parsed

    events = queue.Queue()

    def on_progress(stage, done=0, total=0):
        if stage == 'page':
            events.put({'event': 'stage', 'stage': stage,
                        'message': f'Page {done} of {total}', 'done': 0, 'total': 0})
            return
        events.put({'event': 'stage', 'stage': stage,
                    'message': STAGE_MESSAGES.get(stage, 'Working…'),
                    'done': done, 'total': total})

    def worker():
        try:
            # The first handwritten request imports TensorFlow and loads the
            # weights, which takes about ten seconds. Announce it instead of
            # letting the UI look hung.
            if mode == 'handwritten' and _recognizer is None:
                on_progress('loading')
                load_handwritten_model()

            payload = run_extraction(filepath, filename, mode, layout_mode,
                                     on_progress=on_progress)
            if 'error' in payload:
                events.put({'event': 'error', 'error': payload['error']})
            else:
                payload['event'] = 'result'
                events.put(payload)
        except Exception as e:
            events.put({'event': 'error', 'error': f'Processing failed: {e}'})
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
            events.put(None)          # sentinel: no more events

    def generate():
        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = events.get()
            if item is None:
                return
            yield json.dumps(item, ensure_ascii=False) + '\n'

    return Response(stream_with_context(generate()),
                    mimetype='application/x-ndjson',
                    headers={'Cache-Control': 'no-store',
                             'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    app.run(debug=True)
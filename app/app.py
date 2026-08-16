import os
import io
import json
import uuid
import numpy as np
from flask import Flask, render_template, request, jsonify
import pytesseract
import cv2
import fitz  # PyMuPDF
from PIL import Image

app = Flask(__name__)

# ---------- Printed model (Tesseract) config ----------
TESSERACT_CMD = r'D:\Program Files\Tesseract-OCR\tesseract.exe'
TESSDATA_DIR = r'D:\Assignments\BSc\Sem2\Research\SinLens\tessdata'
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
PRINTED_MODEL_NAME = 'sin_sinlens_v4'

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------- Handwritten model (CRNN) config ----------
HW_CHECKPOINT_DIR = r'D:\Assignments\BSc\Sem2\Research\SinLens\output\checkpoints\handwritten'
HW_WEIGHTS_PATH = os.path.join(HW_CHECKPOINT_DIR, 'sinlens_crnn_best.weights.h5')
HW_VOCAB_PATH = os.path.join(HW_CHECKPOINT_DIR, 'sinlens_crnn_vocab.json')

IMG_HEIGHT = 64
MAX_WIDTH = 768
DOWNSAMPLE_FACTOR = 8

_hw_model = None
_idx_to_char = None
_blank_idx = None


def load_handwritten_model():
    """Lazy-load the CRNN model + vocab (only once, on first handwritten request)."""
    global _hw_model, _idx_to_char, _blank_idx
    if _hw_model is not None:
        return

    import tensorflow as tf
    from tensorflow.keras.layers import (
        Input, Conv2D, MaxPool2D, BatchNormalization, Activation,
        Permute, Reshape, Bidirectional, LSTM, Dense
    )
    from tensorflow.keras.models import Model

    with open(HW_VOCAB_PATH, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)
    _idx_to_char = {int(k): v for k, v in vocab_data['idx_to_char'].items()}
    num_classes = len(_idx_to_char) + 1
    _blank_idx = num_classes - 1

    inp = Input(shape=(IMG_HEIGHT, MAX_WIDTH, 1), name='backbone_input')

    x = Conv2D(32, (3, 3), padding='same', name='backbone_conv1a')(inp)
    x = BatchNormalization(name='backbone_bn1a')(x)
    x = Activation('relu')(x)
    x = Conv2D(32, (3, 3), padding='same', name='backbone_conv1b')(x)
    x = BatchNormalization(name='backbone_bn1b')(x)
    x = Activation('relu')(x)
    x = MaxPool2D(pool_size=(2, 2), name='backbone_pool1')(x)

    x = Conv2D(64, (3, 3), padding='same', name='backbone_conv2a')(x)
    x = BatchNormalization(name='backbone_bn2a')(x)
    x = Activation('relu')(x)
    x = Conv2D(64, (3, 3), padding='same', name='backbone_conv2b')(x)
    x = BatchNormalization(name='backbone_bn2b')(x)
    x = Activation('relu')(x)
    x = MaxPool2D(pool_size=(2, 2), name='backbone_pool2')(x)

    x = Conv2D(128, (3, 3), padding='same', name='backbone_conv3a')(x)
    x = BatchNormalization(name='backbone_bn3a')(x)
    x = Activation('relu')(x)
    x = MaxPool2D(pool_size=(2, 2), name='backbone_pool3')(x)

    x = Permute((2, 1, 3), name='swap_h_w')(x)
    w = x.shape[1]
    h = x.shape[2]
    x = Reshape((w, h * 128), name='reshape_to_seq')(x)

    x = Bidirectional(LSTM(256, return_sequences=True), name='bilstm_1')(x)
    x = Bidirectional(LSTM(256, return_sequences=True), name='bilstm_2')(x)
    out = Dense(num_classes, activation='softmax', name='ctc_out')(x)

    model = Model(inp, out, name='sinlens_crnn')
    model.load_weights(HW_WEIGHTS_PATH)
    _hw_model = model


def preprocess_handwritten(pil_img):
    """Same pipeline used in training: grayscale, fixed height, padded width."""
    img = pil_img.convert('L')
    w, h = img.size
    new_w = max(1, int(w * (IMG_HEIGHT / h)))
    img = img.resize((new_w, IMG_HEIGHT))
    arr = np.array(img, dtype=np.float32) / 255.0

    if new_w >= MAX_WIDTH:
        arr = arr[:, :MAX_WIDTH]
    else:
        pad = np.ones((IMG_HEIGHT, MAX_WIDTH - new_w), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)

    return arr[..., np.newaxis]


def ctc_decode_greedy(preds):
    pred_ids = np.argmax(preds, axis=-1)
    results = []
    for seq in pred_ids:
        chars = []
        prev = -1
        for idx in seq:
            if idx != prev and idx != _blank_idx:
                chars.append(_idx_to_char.get(int(idx), ''))
            prev = idx
        results.append(''.join(chars))
    return results


def run_handwritten_ocr(pil_img):
    load_handwritten_model()
    x = preprocess_handwritten(pil_img)
    x = np.expand_dims(x, axis=0)
    preds = _hw_model.predict(x, verbose=0)
    return ctc_decode_greedy(preds)[0].strip()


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


def extract_handwritten_from_image(filepath):
    pil_img = Image.open(filepath)
    text = run_handwritten_ocr(pil_img)
    return text, 1


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/extract', methods=['POST'])
def extract():
    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({'error': 'No file was uploaded.'}), 400

    mode = request.form.get('mode', 'printed')
    file = request.files['image']
    filename = file.filename.lower()
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(filepath)

    try:
        if mode == 'handwritten':
            if filename.endswith('.pdf'):
                return jsonify({'error': 'Handwritten mode currently supports single-line images only, not PDFs.'}), 400
            text, pages = extract_handwritten_from_image(filepath)
            file_type = 'image'
        else:
            if filename.endswith('.pdf'):
                text, pages = extract_printed_from_pdf(filepath)
                file_type = 'pdf'
            else:
                text, pages = extract_printed_from_image(filepath)
                file_type = 'image'

        if not text:
            return jsonify({'error': 'No Sinhala text could be detected in this file.'}), 200

        return jsonify({'text': text, 'file_type': file_type, 'pages': pages, 'mode': mode})

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == '__main__':
    app.run(debug=True)
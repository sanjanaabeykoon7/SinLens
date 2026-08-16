import os
import uuid
from flask import Flask, render_template, request, jsonify
import pytesseract
import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image

app = Flask(__name__)

TESSERACT_CMD = r'D:\Program Files\Tesseract-OCR\tesseract.exe'
TESSDATA_DIR = r'D:\Assignments\BSc\Sem2\Research\SinLens\tessdata'
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
MODEL_NAME = 'sin_sinlens_v4'

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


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
    """Run OCR on a preprocessed PIL image."""
    config = f'--tessdata-dir {TESSDATA_DIR} --psm 6 --oem 1'
    return pytesseract.image_to_string(pil_img, lang=MODEL_NAME, config=config).strip()


def extract_from_image(filepath):
    """Process a single image file."""
    pil_img = Image.open(filepath)
    processed = preprocess_image(pil_img)
    text = run_ocr(processed)
    if not text:
        text = run_ocr(pil_img)
    return text, 1


def extract_from_pdf(filepath):
    """Process each page of a PDF and combine results."""
    doc = fitz.open(filepath)
    all_text = []
    total_pages = len(doc)

    for page_num in range(total_pages):
        page = doc[page_num]
        # Render page at 300 DPI
        mat = fitz.Matrix(300 / 72, 300 / 72)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_data = pix.tobytes("png")

        # Convert to PIL
        import io
        pil_img = Image.open(io.BytesIO(img_data))

        processed = preprocess_image(pil_img)
        text = run_ocr(processed)
        if not text:
            text = run_ocr(pil_img)

        if text:
            all_text.append(f"--- Page {page_num + 1} ---\n{text}")

    doc.close()
    return '\n\n'.join(all_text), total_pages


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/extract', methods=['POST'])
def extract():
    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({'error': 'No file was uploaded.'}), 400

    file = request.files['image']
    filename = file.filename.lower()
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(filepath)

    try:
        if filename.endswith('.pdf'):
            text, pages = extract_from_pdf(filepath)
            file_type = 'pdf'
        else:
            text, pages = extract_from_image(filepath)
            file_type = 'image'

        if not text:
            return jsonify({
                'error': 'No Sinhala text could be detected in this file.'
            }), 200

        return jsonify({
            'text': text,
            'file_type': file_type,
            'pages': pages
        })

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == '__main__':
    app.run(debug=True)
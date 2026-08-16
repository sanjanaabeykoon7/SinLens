import pytesseract
import cv2
import numpy as np
from PIL import Image
from jiwer import cer
import pandas as pd
import os

pytesseract.pytesseract.tesseract_cmd = r'D:\Program Files\Tesseract-OCR\tesseract.exe'
TESSDATA = r'D:\Assignments\BSc\Sem2\Research\SinLens\tessdata'

def preprocess(img_path):
    img = cv2.imread(img_path)
    # Upscale
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Binarize
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Denoise
    denoised = cv2.fastNlMeansDenoising(binary, h=30)
    return Image.fromarray(denoised)

df = pd.read_csv('data/test/printed_labels.csv', encoding='utf-8')

results = []
count = 0
MAX_IMAGES = 100

for _, row in df.iterrows():
    if count >= MAX_IMAGES:
        break

    img_path = f"data/test/printed/{row['file_name']}.png"
    if not os.path.exists(img_path):
        continue

    actual = str(row['text']).strip()

    try:
        # Without preprocessing
        image = Image.open(img_path)
        no_pre = pytesseract.image_to_string(
            image, lang='sin_sinlens_v2',
            config=f'--tessdata-dir {TESSDATA}'
        ).strip()

        # With preprocessing
        processed = preprocess(img_path)
        with_pre = pytesseract.image_to_string(
            processed, lang='sin_sinlens_v2',
            config=f'--tessdata-dir {TESSDATA}'
        ).strip()

        if len(actual) > 0:
            cer_no = cer(actual, no_pre) if no_pre else 1.0
            cer_with = cer(actual, with_pre) if with_pre else 1.0
            results.append({
                'cer_no_pre': cer_no,
                'cer_with_pre': cer_with
            })
            count += 1

    except Exception as e:
        print(f"Error: {e}")
        continue

avg_no = sum(r['cer_no_pre'] for r in results) / len(results)
avg_with = sum(r['cer_with_pre'] for r in results) / len(results)

print(f"Images evaluated: {len(results)}")
print(f"CER without preprocessing: {avg_no:.2%}")
print(f"CER with preprocessing:    {avg_with:.2%}")
print(f"Improvement from preprocessing: {(avg_no - avg_with):.2%}")
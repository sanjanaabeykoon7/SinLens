import pytesseract
import cv2
from PIL import Image
from jiwer import cer
import pandas as pd
import os

pytesseract.pytesseract.tesseract_cmd = r'D:\Program Files\Tesseract-OCR\tesseract.exe'
TESSDATA = r'D:\Assignments\BSc\Sem2\Research\SinLens\tessdata'

def preprocess(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    denoised = cv2.fastNlMeansDenoising(binary, h=30)
    return Image.fromarray(denoised)

df = pd.read_csv('data/test/printed_labels.csv', encoding='utf-8')
samples = []
for _, row in df.iterrows():
    img_path = f"data/test/printed/{row['file_name']}.png"
    if os.path.exists(img_path):
        samples.append((img_path, str(row['text']).strip()))
    if len(samples) >= 100:
        break

processed_images = [(preprocess(p), text) for p, text in samples]

tests = [
    ("baseline (sin) + psm3 ", "sin", "--psm 3 --oem 1"),
    ("baseline (sin) + psm13", "sin", "--psm 13 --oem 1"),
    ("finetuned (v2) + psm3 ", "sin_sinlens_v2", "--psm 3 --oem 1"),
    ("finetuned (v2) + psm13", "sin_sinlens_v2", "--psm 13 --oem 1"),
]

print(f"Testing on {len(processed_images)} images...\n")

for name, lang, flags in tests:
    cers = []
    for img, actual in processed_images:
        try:
            config = f'--tessdata-dir {TESSDATA} {flags}'
            pred = pytesseract.image_to_string(img, lang=lang, config=config).strip()
            cers.append(cer(actual, pred) if pred else 1.0)
        except Exception:
            cers.append(1.0)
    avg = sum(cers) / len(cers)
    print(f"{name} -> CER: {avg:.2%}")
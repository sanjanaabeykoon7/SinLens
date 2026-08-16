import pytesseract
from PIL import Image
from jiwer import cer
import pandas as pd
import os

pytesseract.pytesseract.tesseract_cmd = r'D:\Program Files\Tesseract-OCR\tesseract.exe'
TESSDATA = r'D:\Assignments\BSc\Sem2\Research\SinLens\tessdata'

# Load test labels
df = pd.read_csv('data/test/printed_labels.csv', encoding='utf-8')

results = []
count = 0
MAX_IMAGES = 100  # Test on 100 images

for _, row in df.iterrows():
    if count >= MAX_IMAGES:
        break

    img_path = f"data/test/printed/{row['file_name']}.png"
    if not os.path.exists(img_path):
        continue

    actual = str(row['text']).strip()

    try:
        image = Image.open(img_path)

        baseline = pytesseract.image_to_string(
            image, lang='sin',
            config=f'--tessdata-dir {TESSDATA}'
        ).strip()

        finetuned = pytesseract.image_to_string(
            image, lang='sin_sinlens_v2',
            config=f'--tessdata-dir {TESSDATA}'
        ).strip()

        if len(actual) > 0:
            cer_baseline = cer(actual, baseline) if baseline else 1.0
            cer_finetuned = cer(actual, finetuned) if finetuned else 1.0
            results.append({
                'actual': actual,
                'baseline': baseline,
                'finetuned': finetuned,
                'cer_baseline': cer_baseline,
                'cer_finetuned': cer_finetuned
            })
            count += 1

    except Exception as e:
        print(f"Error on {img_path}: {e}")
        continue

# Calculate average CER
avg_baseline = sum(r['cer_baseline'] for r in results) / len(results)
avg_finetuned = sum(r['cer_finetuned'] for r in results) / len(results)

print(f"Images evaluated: {len(results)}")
print(f"Average CER - Baseline (sin):        {avg_baseline:.2%}")
print(f"Average CER - Fine-tuned (v2):       {avg_finetuned:.2%}")
print(f"Improvement:                          {(avg_baseline - avg_finetuned):.2%}")

# Show 5 sample results
print("\n--- Sample Results ---")
for r in results[:5]:
    print(f"Actual:    {r['actual'][:50]}")
    print(f"Baseline:  {r['baseline'][:50]}")
    print(f"Finetuned: {r['finetuned'][:50]}")
    print(f"CER B: {r['cer_baseline']:.2%} | CER F: {r['cer_finetuned']:.2%}")
    print("---")
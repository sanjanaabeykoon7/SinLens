import os
import subprocess

TESSERACT = r"D:\Program Files\Tesseract-OCR\tesseract.exe"
TRAIN_DIR = r"D:\Assignments\BSc\Sem2\Research\SinLens\output\printed_train"

images = [f for f in os.listdir(TRAIN_DIR) if f.endswith('.png')][:100]
total = len(images)

print(f"Generating lstmbox files for {total} images...")

for i, img_file in enumerate(images):
    img_path = os.path.join(TRAIN_DIR, img_file)
    base = os.path.join(TRAIN_DIR, img_file.replace('.png', ''))

    cmd = [
        TESSERACT,
        img_path,
        base,
        "--tessdata-dir", r"D:\Program Files\Tesseract-OCR\tessdata",
        "-l", "sin",
        "--psm", "6",
        "lstmbox"
    ]

    subprocess.run(cmd, capture_output=True)

    if i % 20 == 0:
        print(f"Progress: {i}/{total}")

print("Done!")
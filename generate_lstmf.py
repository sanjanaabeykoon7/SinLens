import os
import subprocess

TESSERACT = r"D:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA = r"D:\Assignments\BSc\Sem2\Research\SinLens\tessdata"
TRAIN_DIR = r"D:\Assignments\BSc\Sem2\Research\SinLens\output\printed_train"

images = [f for f in os.listdir(TRAIN_DIR) if f.endswith('.png')][:100]
total = len(images)

print(f"Converting {total} images to lstmf format...")

for i, img_file in enumerate(images):
    img_path = os.path.join(TRAIN_DIR, img_file)
    base = os.path.join(TRAIN_DIR, img_file.replace('.png', ''))

    cmd = [
        TESSERACT,
        img_path,
        base,
        "--tessdata-dir", TESSDATA,
        "-l", "sin",
        "lstm.train"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if i % 1000 == 0:
        print(f"Progress: {i}/{total}")

print("Done! All lstmf files generated.")
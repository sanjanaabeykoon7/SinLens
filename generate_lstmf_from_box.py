import os
import subprocess

TESSERACT = r"D:\Program Files\Tesseract-OCR\tesseract.exe"
TRAIN_DIR = r"D:\Assignments\BSc\Sem2\Research\SinLens\output\printed_train"

box_files = [f for f in os.listdir(TRAIN_DIR) if f.endswith('.box')]
total = len(box_files)

print(f"Generating lstmf files for {total} images...")

for i, box_file in enumerate(box_files):
    base_name = box_file.replace('.box', '')
    img_path = os.path.join(TRAIN_DIR, base_name + '.png')
    base_path = os.path.join(TRAIN_DIR, base_name)

    cmd = [
        TESSERACT,
        img_path,
        base_path,
        "--tessdata-dir", r"D:\Program Files\Tesseract-OCR\tessdata",
        "-l", "sin",
        "--psm", "6",
        "lstm.train"
    ]

    subprocess.run(cmd, capture_output=True)

    if i % 20 == 0:
        print(f"Progress: {i}/{total}")

print("Done!")
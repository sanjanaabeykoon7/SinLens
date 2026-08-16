import os
import subprocess

TRAIN_DIR = "/mnt/d/Assignments/BSc/Sem2/Research/SinLens/output/printed_train"

images = [f for f in os.listdir(TRAIN_DIR) if f.endswith('.tiff')]
total = len(images)

print(f"Found {total} tiff files. Generating lstmf...")

for i, img_file in enumerate(images):
    base = os.path.join(TRAIN_DIR, img_file.replace('.tiff', ''))
    img_path = os.path.join(TRAIN_DIR, img_file)

    cmd = [
        "tesseract", img_path, base,
        "--tessdata-dir", "/usr/share/tesseract-ocr/5/tessdata",
        "-l", "sin", "lstm.train"
    ]

    subprocess.run(cmd, capture_output=True)

    if i % 1000 == 0:
        print(f"Progress: {i}/{total}")

print("All done!")

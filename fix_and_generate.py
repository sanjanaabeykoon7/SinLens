import os
import subprocess
from PIL import Image

TRAIN_DIR = "/mnt/d/Assignments/BSc/Sem2/Research/SinLens/output/printed_train"
TESSDATA = "/usr/share/tesseract-ocr/5/tessdata"

png_files = [f for f in os.listdir(TRAIN_DIR) if f.endswith('.png')]
total = len(png_files)
success = 0

print(f"Processing {total} images...")

for i, png_file in enumerate(png_files):
    base = png_file.replace('.png', '')
    base_path = os.path.join(TRAIN_DIR, base)
    gt_file = base_path + '.gt.txt'
    tiff_file = base_path + '.tiff'
    box_file = base_path + '.box'
    lstmf_file = base_path + '.lstmf'

    # Skip if lstmf already exists
    if os.path.exists(lstmf_file):
        success += 1
        continue

    if not os.path.exists(gt_file):
        continue

    # Read ground truth
    with open(gt_file, 'r', encoding='utf-8') as f:
        text = f.read().strip()

    # Upscale image to tiff with 300 DPI
    img = Image.open(base_path + '.png')
    w, h = img.size
    img_resized = img.resize((w*2, h*2), Image.LANCZOS)
    new_w, new_h = img_resized.size
    img_resized.save(tiff_file, dpi=(300, 300))

    # Write box file - one character per line
    with open(box_file, 'w', encoding='utf-8') as f:
        for char in text:
            f.write(f"{char} 0 0 {new_w} {new_h} 0\n")

    # Generate lstmf
    cmd = [
        "tesseract", tiff_file, base_path,
        "--tessdata-dir", TESSDATA,
        "-l", "sin", "lstm.train"
    ]
    result = subprocess.run(cmd, capture_output=True)

    if os.path.exists(lstmf_file):
        success += 1
        if os.path.exists(tiff_file):
            os.remove(tiff_file)

    if i % 1000 == 0:
        print(f"Progress: {i}/{total}, Success: {success}")

print(f"Done! {success}/{total} lstmf files created.")

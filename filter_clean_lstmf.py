import os
import subprocess

TESSDATA = "/usr/share/tesseract-ocr/5/tessdata"
TRAIN_DIR = "/mnt/d/Assignments/BSc/Sem2/Research/SinLens/output/printed_train"
LIST_FILE = "/mnt/d/Assignments/BSc/Sem2/Research/SinLens/output/printed_lstmf_train.txt"
CLEAN_LIST = "/mnt/d/Assignments/BSc/Sem2/Research/SinLens/output/printed_lstmf_clean.txt"

# Characters that cause encoding failures
PROBLEMATIC = ['»', '«', '…', '"', '"', 'A', 'B', 'C', 'D', 'E', 'F', 
               'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 
               'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

with open(LIST_FILE, 'r') as f:
    lstmf_files = f.read().strip().split('\n')

clean = []
skipped = 0

for lstmf_path in lstmf_files:
    base = lstmf_path.replace('.lstmf', '')
    gt_file = base + '.gt.txt'

    if not os.path.exists(gt_file):
        skipped += 1
        continue

    with open(gt_file, 'r', encoding='utf-8') as f:
        text = f.read().strip()

    # Skip if contains problematic characters
    has_problem = any(c in text for c in PROBLEMATIC)
    if has_problem:
        skipped += 1
        continue

    # Skip if text is too short or too long
    if len(text) < 3 or len(text) > 100:
        skipped += 1
        continue

    clean.append(lstmf_path)

with open(CLEAN_LIST, 'w') as f:
    f.write('\n'.join(clean))

print(f"Clean samples: {len(clean)}")
print(f"Skipped: {skipped}")
print(f"Saved to: {CLEAN_LIST}")

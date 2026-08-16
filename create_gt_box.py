import os

TRAIN_DIR = r"D:\Assignments\BSc\Sem2\Research\SinLens\output\printed_train"

png_files = [f for f in os.listdir(TRAIN_DIR) if f.endswith('.png')][:5]

for png_file in png_files:
    base = png_file.replace('.png', '')
    gt_file = os.path.join(TRAIN_DIR, base + '.gt.txt')
    box_file = os.path.join(TRAIN_DIR, base + '.box')

    if not os.path.exists(gt_file):
        continue

    with open(gt_file, 'r', encoding='utf-8') as f:
        text = f.read().strip()

    # Write correct box file with ground truth
    with open(box_file, 'w', encoding='utf-8') as f:
        f.write(f"{text} 0 0 1476 73 0\n")

    print(f"Created box: {base}")

print("Done!")
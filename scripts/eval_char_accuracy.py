"""Character-level accuracy for both models, on their held-out test sets.

Accuracy here is exactly `1 - CER` on the corpus level: total edit distance
over total reference characters, never the mean of per-line rates (averaging
per-line over-weights short lines -- the handwritten set has 3-character
labels where one error is 33%). That identity is the point: accuracy is a
restatement of CER for a general audience, not a second measurement, and this
script exists so the published number is computed from the models rather than
from arithmetic on a number in a README.

    python scripts/eval_char_accuracy.py                # both
    python scripts/eval_char_accuracy.py --model printed --limit 500

Printed runs Tesseract once over a list file rather than once per image: a
process launch per line dominates everything else at 10k lines.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sinlens.decode import levenshtein                                # noqa: E402

TESSERACT_CMD = os.environ.get('TESSERACT_CMD', r'D:\Program Files\Tesseract-OCR\tesseract.exe')
TESSDATA_DIR = ROOT / 'tessdata'
PRINTED_MODEL = 'sin_sinlens_v5'
# PSM 6 -- the mode the app serves with, and the only one that can segment a
# page. PSM 13 (raw line, no layout analysis) scores better on this test set,
# because the set is pre-cropped lines, but it cannot process a full page at
# all: it reads the whole page as one line. The deliverable is full-page PDFs,
# so the served mode and the reported number are both PSM 6.
PRINTED_PSM = '6'


def read_labels(csv_path):
    with open(csv_path, encoding='utf-8') as fh:
        return [(row['file_name'], row['text']) for row in csv.DictReader(fh)]


def score(predictions, references):
    """Corpus CER, accuracy and the totals they came from."""
    errors = sum(levenshtein(p, r) for p, r in zip(predictions, references))
    total = sum(len(r) for r in references)
    cer = errors / total
    return {
        'lines': len(references),
        'reference_chars': total,
        'edit_distance': errors,
        'cer_percent': round(cer * 100, 2),
        'char_accuracy_percent': round((1 - cer) * 100, 2),
        'exact_line_match_percent': round(
            100 * sum(p == r for p, r in zip(predictions, references)) / len(references), 2),
    }


def eval_printed(limit=None, psm=PRINTED_PSM, model=PRINTED_MODEL):
    rows = read_labels(ROOT / 'data' / 'test' / 'printed_labels.csv')
    if limit:
        rows = rows[:limit]
    img_dir = ROOT / 'data' / 'test' / 'printed'

    kept, refs = [], []
    for name, text in rows:
        path = img_dir / f'{name}.png'
        if path.exists():
            kept.append(str(path))
            refs.append(text)

    with tempfile.TemporaryDirectory() as tmp:
        list_file = Path(tmp) / 'images.txt'
        list_file.write_text('\n'.join(kept), encoding='utf-8')
        out_base = Path(tmp) / 'out'
        cmd = [TESSERACT_CMD, str(list_file), str(out_base),
               '--tessdata-dir', str(TESSDATA_DIR),
               '--psm', psm, '--oem', '1', '-l', model]
        started = time.time()
        subprocess.run(cmd, check=True, capture_output=True)
        elapsed = time.time() - started
        pages = out_base.with_suffix('.txt').read_text(encoding='utf-8').split('\f')

    # Tesseract emits one page per input image, separated by form feeds; the
    # trailing split element is empty.
    preds = [p.strip().replace('\n', ' ') for p in pages][:len(refs)]
    if len(preds) != len(refs):
        raise RuntimeError(f'{len(preds)} outputs for {len(refs)} images')

    out = score(preds, refs)
    out.update(model=model, psm=psm, seconds=round(elapsed, 1))
    return out


def eval_handwritten(limit=None):
    from sinlens import charset as cs
    from sinlens.infer import Recognizer

    rows = read_labels(ROOT / 'data' / 'test' / 'hw_labels.csv')
    if limit:
        rows = rows[:limit]
    img_dir = ROOT / 'data' / 'test' / 'handwritten'

    weights = ROOT / 'output' / 'checkpoints' / 'handwritten' / 'sinlens_crnn.weights.h5'
    rec = Recognizer(str(weights))
    paths, refs = [], []
    for name, text in rows:
        path = img_dir / (name if name.endswith('.png') else f'{name}.png')
        if path.exists():
            paths.append(str(path))
            refs.append(text)

    from PIL import Image
    started = time.time()
    preds = []
    for i in range(0, len(paths), 16):                 # same batch size as serving
        batch = [Image.open(q) for q in paths[i:i + 16]]
        preds.extend(rec.recognize_batch(batch))
        for img in batch:
            img.close()
    elapsed = time.time() - started

    # The recogniser returns '' for a line it refuses (past the 16:1 aspect
    # cap). Those are reported separately: counting them as total failures and
    # dropping them are both defensible, and the two numbers should be visible.
    rejected = [i for i, p in enumerate(preds) if p == '']
    out = score(preds, refs)
    kept = [(p, r) for i, (p, r) in enumerate(zip(preds, refs)) if i not in set(rejected)]
    out.update(
        model='sinlens_crnn',
        seconds=round(elapsed, 1),
        rejected_lines=len(rejected),
        accepted=score([p for p, _ in kept], [r for _, r in kept]),
        charset_classes=cs.load().num_classes,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['printed', 'handwritten', 'both'], default='both')
    ap.add_argument('--limit', type=int, default=None, help='first N test lines only')
    ap.add_argument('--psm', default=PRINTED_PSM, help='Tesseract page segmentation mode')
    ap.add_argument('--printed-model', default=PRINTED_MODEL, help='traineddata name in tessdata/')
    args = ap.parse_args()

    results = {}
    if args.model in ('printed', 'both'):
        results['printed'] = eval_printed(args.limit, args.psm, args.printed_model)
    if args.model in ('handwritten', 'both'):
        results['handwritten'] = eval_handwritten(args.limit)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

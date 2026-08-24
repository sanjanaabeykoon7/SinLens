"""Measure the page pipeline by building pages out of held-out test lines.

There is no full-page handwritten ground truth in this project -- the dataset is
pre-cropped lines -- so segmentation cannot be evaluated directly on real pages.
What it *can* be evaluated on is pages assembled from lines whose transcription
and true box are both known. Then two numbers separate the two failure modes:

    oracle CER   feed the true line crops straight to the recogniser
    page CER     feed the whole page through deskew -> detect -> split -> read

The gap between them is the cost of segmentation, isolated from recognition.
An oracle CER near the 26.83% line-level result confirms the harness is sane.

Honest limits, which belong in the write-up next to any number this prints:
synthetic pages have a uniform white background, no ruled lines, no show-through
from the reverse side, no touching ascenders between lines, and a single known
skew angle. They are strictly easier than a phone photo of a real page. Treat
this as a regression test for the pipeline, not as a claim about field accuracy.

Usage:
    python scripts/eval_page_pipeline.py --pages 12 --lines-per-page 10
"""

import argparse
import csv
import json
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import decode, page, segment as seg   # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), '..')
TEST_LABELS = os.path.join(REPO, 'data/test/hw_labels.csv')
TEST_IMAGES = os.path.join(REPO, 'data/test/handwritten')
CHECKPOINTS = os.path.join(REPO, 'output/checkpoints/handwritten')


def load_test_lines():
    with open(TEST_LABELS, encoding='utf-8') as f:
        rows = [(r['file_name'], r['text']) for r in csv.DictReader(f)]
    out = []
    for name, text in rows:
        path = os.path.join(TEST_IMAGES, name + '.png')
        if os.path.exists(path) and text.strip():
            out.append((path, text.strip()))
    return out


def build_page(lines, rng, margin=90, gap=46, para_every=4, skew=0.0,
               line_height=96):
    """Compose real line crops onto a blank page. Returns (image, texts, boxes).

    Crops are normalised to a common height first. The dataset's crops range
    from 222x58 to 7582x1011 -- they were cut from pages scanned at different
    resolutions -- so pasting them at native size builds a page whose lines
    differ in scale by 17x. No real page looks like that, and it makes the
    detector's job either trivial or impossible depending on the draw. Aspect
    ratio, which is what the splitter actually keys on, is preserved.
    """
    crops = []
    for path, _ in lines:
        with Image.open(path) as im:
            im = im.convert('L')
            scale = line_height / im.height
            crops.append(im.resize((max(1, round(im.width * scale)), line_height),
                                   Image.LANCZOS))
    texts = [t for _, t in lines]

    width = max(c.width for c in crops) + 2 * margin
    gaps, y = [], margin
    for i, crop in enumerate(crops):
        para = i > 0 and i % para_every == 0
        y += (gap * 2 if para else gap) if i else 0
        gaps.append((y, para))
        y += crop.height
    height = y + margin

    canvas = Image.new('L', (width, height), 255)
    boxes = []
    for crop, (top, para) in zip(crops, gaps):
        x = margin + rng.randint(0, 40)          # ragged left edge, as in life
        canvas.paste(crop, (x, top))
        boxes.append(seg.LineBox(x, top, crop.width, crop.height, para_break=para))

    if skew:
        canvas = seg.rotate(canvas, -skew)       # rotate in; deskew undoes it
    return canvas, texts, boxes


def iou(a, b):
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    ix = max(0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages', type=int, default=12)
    ap.add_argument('--lines-per-page', type=int, default=10)
    ap.add_argument('--skew', type=float, default=1.5,
                    help='degrees of skew to apply; deskew must remove it')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--dump', default='', help='directory for box overlays')
    ap.add_argument('--json', default='', help='write the totals to this file')
    args = ap.parse_args()

    from sinlens import infer
    recognizer = infer.load_best_available(CHECKPOINTS)
    if recognizer is None:
        sys.exit(f'no handwritten checkpoint in {CHECKPOINTS}')
    print(f'recogniser format: {recognizer.format}\n')

    pool = load_test_lines()
    rng = random.Random(args.seed)
    rng.shuffle(pool)

    # All three variants are scored page-by-page against the same reference so
    # the denominators match. Scoring the oracle per line and the pipeline per
    # page would silently compare different totals -- newlines count as
    # characters -- and make the pipeline look better than it is.
    oracle_pred, oracle_split_pred, page_pred, refs = [], [], [], []
    detected, expected, matched, skews = 0, 0, 0, []

    for p in range(args.pages):
        start = p * args.lines_per_page
        chunk = pool[start:start + args.lines_per_page]
        if len(chunk) < args.lines_per_page:
            break
        skew = args.skew * (1 if p % 2 == 0 else -1)
        flat_img, texts, true_boxes = build_page(chunk, rng, skew=0.0)
        skewed_img = seg.rotate(flat_img, -skew)

        # --- oracle: perfect line boxes, so this is pure recognition ---
        crops = [Image.open(path).convert('L') for path, _ in chunk]
        oracle_pred.append('\n'.join(recognizer.recognize_batch(crops)))

        # --- oracle + splitter: perfect boxes, but over-wide lines get cut ---
        split_lines = []
        for crop in crops:
            mask = seg.binarize(seg.to_gray(crop))
            pieces = seg.split_to_fit(crop, mask)
            split_lines.append(' '.join(p for p in recognizer.recognize_batch(pieces) if p))
        oracle_split_pred.append('\n'.join(split_lines))

        # --- full pipeline, on the skewed page ---
        result = page.recognize_page(recognizer, skewed_img)
        page_pred.append(result.text.replace('\n\n', '\n'))
        refs.append('\n'.join(texts))

        # The ideal correction is NOT simply +skew. These crops are real
        # handwriting and their baselines are already tilted -- measured over 60
        # test lines, mean -1.08 deg with a 3.13 deg spread -- so a page built
        # from them is tilted before anything is applied to it. Scoring against
        # +skew alone charges the estimator for correctly finding that tilt.
        # Calibrate on the unskewed page with the same estimator instead.
        intrinsic = seg.segment_page(flat_img).skew_deg
        skews.append(result.skew_deg - (skew + intrinsic))

        # --- box accuracy, measured on the unskewed page ---
        # Deskewing re-expands the canvas, so a detected box on the corrected
        # page is in a different coordinate frame from the true box. Comparing
        # them there measures the frame shift, not the detector. Run the
        # detector on the flat page instead and keep the two questions apart.
        layout = seg.segment_page(flat_img, do_deskew=False)
        expected += len(true_boxes)
        detected += len(layout.lines)
        for tb in true_boxes:
            if any(iou(tb, db) > 0.5 for db in layout.lines):
                matched += 1

        print(f'page {p + 1:2d}  skew {skew:+.1f} -> corrected {result.skew_deg:+.1f}'
              f'  boxes {len(layout.lines)}/{len(true_boxes)}  {result.summary()}')

        if args.dump:
            os.makedirs(args.dump, exist_ok=True)
            seg.render_boxes(layout).save(os.path.join(args.dump, f'page{p + 1:02d}.png'))
            seg.render_boxes(seg.segment_page(skewed_img)).save(
                os.path.join(args.dump, f'page{p + 1:02d}_deskewed.png'))

    if not refs:
        sys.exit('not enough test lines to build a page')

    oracle = 100 * decode.cer(oracle_pred, refs)
    oracle_split = 100 * decode.cer(oracle_split_pred, refs)
    full = 100 * decode.cer(page_pred, refs)

    print('\n' + '=' * 64)
    print(f'lines detected        : {detected} / {expected} true')
    print(f'matched at IoU > 0.5  : {matched} / {expected} '
          f'({100 * matched / expected:.1f}%)')
    print(f'residual skew         : {np.mean(np.abs(skews)):.2f} deg mean, '
          f'{np.max(np.abs(skews)):.2f} max  (vs applied + intrinsic tilt)')
    print()
    print(f'  CER, true boxes             : {oracle:6.2f}%   <- recognition alone')
    print(f'  CER, true boxes + splitter  : {oracle_split:6.2f}%   '
          f'({oracle_split - oracle:+.2f} from splitting over-wide lines)')
    print(f'  CER, full page pipeline     : {full:6.2f}%   '
          f'({full - oracle_split:+.2f} from detection + deskew)')
    print('=' * 64)
    print('\nSynthetic pages: clean background, no ruled lines, no touching\n'
          'lines. Easier than real scans -- report as a pipeline check.')

    # stdout is lost the moment the terminal scrolls, and every figure printed
    # above is quoted in the report. Persist the totals it was computed from,
    # not just the percentages, so the claim has an artifact behind it.
    if args.json:
        results = {
            'script': os.path.basename(__file__),
            'recognizer_format': recognizer.format,
            'protocol': 'pages assembled from held-out test lines, read whole',
            'config': {
                'pages': len(refs),
                'lines_per_page': args.lines_per_page,
                'skew_deg': args.skew,
                'seed': args.seed,
            },
            'segmentation': {
                'lines_detected': detected,
                'lines_expected': expected,
                'matched_iou_over_0_5': matched,
                'matched_percent': round(100 * matched / expected, 4),
                'residual_skew_mean_deg': round(float(np.mean(np.abs(skews))), 4),
                'residual_skew_max_deg': round(float(np.max(np.abs(skews))), 4),
            },
            'cer_percent': {
                'true_boxes': round(oracle, 4),
                'true_boxes_plus_splitter': round(oracle_split, 4),
                'full_page_pipeline': round(full, 4),
            },
            'char_accuracy_percent': {
                'full_page_pipeline': round(100 - full, 4),
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w', encoding='utf-8') as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print()
        print('results written to %s' % args.json)


if __name__ == '__main__':
    main()

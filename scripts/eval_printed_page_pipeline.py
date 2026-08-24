"""Measure the PRINTED model on full pages, not on pre-cropped lines.

The printed headline figure (14.74% CER / 85.26% character accuracy) is a
*line-level* number: 10,000 already-cropped test lines, one call to Tesseract
each. The deliverable is full-page PDFs, and a page is harder than a line --
Tesseract has to find the lines itself, and every line it merges, splits or
misses is an error the line-level protocol never sees. This script measures
that, so the printed number can be quoted the same way the handwritten one is
(23.37% CER over the full page pipeline).

It is the printed twin of `eval_page_pipeline.py` and follows the same method:
there is no full-page printed ground truth in this project either -- the test
set is pre-cropped lines -- so pages are assembled out of held-out test lines
whose transcription is known, then read back whole.

    line CER   each true line crop read on its own   <- the 85.26% protocol
    page CER   the assembled page read as one image  <- what the app serves

Both numbers come from `app/app.py` itself (`preprocess_image` + `run_ocr` at
PSM 6, with the empty-result retry), not from a re-implementation, so what is
measured is what the site serves.

Honest limits, which belong next to any number this prints: assembled pages
have a uniform white background, one column, no headings, no tables, no
show-through and a single known skew. They are cleaner than a phone photo of a
textbook, and the lines on them are real scans of Sinhala print at a range of
qualities. Treat this as the page-level protocol for the printed model, and say
how the pages were built whenever the number is quoted.

Usage:
    python scripts/eval_printed_page_pipeline.py
    python scripts/eval_printed_page_pipeline.py --pages 12 --lines-per-page 10 \
        --dump output/segdemo_printed --pdf output/segdemo_printed/printed_pages.pdf
"""

import argparse
import csv
import importlib.util
import json
import os
import random
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import decode                      # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TEST_LABELS = os.path.join(REPO, 'data/test/printed_labels.csv')
TEST_IMAGES = os.path.join(REPO, 'data/test/printed')


def load_serving_code():
    """Import `app/app.py` so the OCR call is literally the served one.

    Loaded by path rather than as a package: `app/` has no `__init__.py`, and
    the point of this script is to avoid a second copy of the serving config.
    """
    spec = importlib.util.spec_from_file_location(
        'sinlens_serving', os.path.join(REPO, 'app', 'app.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_test_lines():
    with open(TEST_LABELS, encoding='utf-8') as f:
        rows = [(r['file_name'], r['text']) for r in csv.DictReader(f)]
    out = []
    for name, text in rows:
        path = os.path.join(TEST_IMAGES, name + '.png')
        if os.path.exists(path) and text.strip():
            out.append((path, text.strip()))
    return out


def build_page(lines, rng, margin=110, gap=34, para_every=4, line_height=48,
               skew=0.0):
    """Compose real printed line crops onto a blank page.

    Returns (image, texts, boxes). Crops are normalised to a common height
    first: the test crops run from 31px to 68px tall because they were cut from
    scans at different resolutions, and a page whose type size changes line to
    line is not a page anyone would print. 48px is about 10pt at 300 DPI, which
    is what the app renders a PDF page at.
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
    tops, y = [], margin
    for i, crop in enumerate(crops):
        if i:
            y += gap * 2 if i % para_every == 0 else gap
        tops.append(y)
        y += crop.height
    height = y + margin

    canvas = Image.new('L', (width, height), 255)
    boxes = []
    for crop, top in zip(crops, tops):
        canvas.paste(crop, (margin, top))       # printed text is flush left
        boxes.append((margin, top, crop.width, crop.height))

    if skew:
        from sinlens import segment as seg
        canvas = seg.rotate(canvas, -skew)
    return canvas, texts, boxes


def overlay(image, boxes):
    """The page with its true line boxes drawn on, for looking at."""
    out = image.convert('RGB')
    draw = ImageDraw.Draw(out)
    for i, (x, y, w, h) in enumerate(boxes, 1):
        draw.rectangle([x - 4, y - 4, x + w + 4, y + h + 4],
                       outline=(220, 40, 90), width=3)
        draw.text((max(0, x - 46), y), str(i), fill=(220, 40, 90))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages', type=int, default=12)
    ap.add_argument('--lines-per-page', type=int, default=10)
    ap.add_argument('--skew', type=float, default=0.0,
                    help='degrees of tilt to build in (Tesseract deskews itself)')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--dump', default='', help='directory for the page images')
    ap.add_argument('--pdf', default='', help='also write the pages as one PDF')
    ap.add_argument('--json', default='', help='write the totals to this file')
    args = ap.parse_args()

    serving = load_serving_code()
    print('printed model      :', serving.PRINTED_MODEL_NAME)
    print('tessdata           :', serving.TESSDATA_DIR)
    print('decoded as served  : preprocess_image + run_ocr, PSM 6\n')

    lines = load_test_lines()
    rng = random.Random(args.seed)
    rng.shuffle(lines)
    need = args.pages * args.lines_per_page
    if len(lines) < need:
        raise SystemExit(f'need {need} test lines, found {len(lines)}')
    chosen = lines[:need]

    if args.dump:
        os.makedirs(args.dump, exist_ok=True)

    page_preds, page_refs = [], []
    line_preds, line_refs = [], []
    page_images = []

    for p in range(args.pages):
        batch = chosen[p * args.lines_per_page:(p + 1) * args.lines_per_page]
        skew = args.skew * (1 if p % 2 == 0 else -1)
        image, texts, boxes = build_page(batch, rng, skew=skew)

        # The page, exactly as the app reads one.
        processed = serving.preprocess_image(image)
        text = serving.run_ocr(processed)
        if not text:
            text = serving.run_ocr(image)

        page_preds.append(text.strip())
        page_refs.append('\n'.join(texts))

        # The same lines one at a time -- the line-level protocol, same sample.
        for (path, ref) in batch:
            crop = Image.open(path)
            got = serving.run_ocr(serving.preprocess_image(crop))
            if not got:
                got = serving.run_ocr(crop)
            line_preds.append(got.strip())
            line_refs.append(ref)

        got_lines = len([l for l in text.splitlines() if l.strip()])
        print('page %2d  %d lines in -> %d lines out   %dx%d px'
              % (p + 1, len(batch), got_lines, image.width, image.height))

        if args.dump:
            image.convert('RGB').save(
                os.path.join(args.dump, 'page%02d.png' % (p + 1)))
            overlay(image, boxes).save(
                os.path.join(args.dump, 'page%02d_boxes.png' % (p + 1)))
        if args.pdf:
            page_images.append(image.convert('RGB'))

    if args.pdf:
        os.makedirs(os.path.dirname(os.path.abspath(args.pdf)), exist_ok=True)
        page_images[0].save(args.pdf, save_all=True, append_images=page_images[1:],
                            resolution=300.0)

    line_cer = decode.cer(line_preds, line_refs)
    page_cer = decode.cer(page_preds, page_refs)
    ref_chars = sum(len(r) for r in page_refs)

    print('\n' + '=' * 64)
    print('pages                 : %d  (%d lines, %d reference characters)'
          % (args.pages, len(line_refs), ref_chars))
    print('built-in skew         : %+.1f deg alternating' % args.skew)
    print()
    print('  CER, line at a time :  %6.2f%%   -> %6.2f%% character accuracy'
          % (line_cer * 100, (1 - line_cer) * 100))
    print('  CER, full page      :  %6.2f%%   -> %6.2f%% character accuracy'
          % (page_cer * 100, (1 - page_cer) * 100))
    print('  cost of the page    :  %+6.2f CER points' % ((page_cer - line_cer) * 100))
    print('=' * 64)
    print('\nPages assembled from held-out test lines: one column, white')
    print('background, no headings or tables. Cleaner than a photographed')
    print('textbook page -- quote the number with how it was measured.')
    if args.dump:
        print('\npages written to %s' % args.dump)
    if args.pdf:
        print('PDF written to %s' % args.pdf)

    # stdout is lost the moment the terminal scrolls, and every figure printed
    # above is quoted in the report. Persist the totals it was computed from,
    # not just the percentages, so the claim has an artifact behind it.
    if args.json:
        results = {
            'script': os.path.basename(__file__),
            'model': serving.PRINTED_MODEL_NAME,
            'psm': 6,
            'protocol': 'pages assembled from held-out test lines, read whole',
            'config': {
                'pages': args.pages,
                'lines_per_page': args.lines_per_page,
                'skew_deg': args.skew,
                'seed': args.seed,
            },
            'totals': {
                'lines': len(line_refs),
                'page_reference_characters': ref_chars,
                'line_reference_characters': sum(len(r) for r in line_refs),
            },
            'line_level': {
                'cer_percent': round(line_cer * 100, 4),
                'char_accuracy_percent': round((1 - line_cer) * 100, 4),
            },
            'page_level': {
                'cer_percent': round(page_cer * 100, 4),
                'char_accuracy_percent': round((1 - page_cer) * 100, 4),
            },
            'cost_of_the_page_points': round((page_cer - line_cer) * 100, 4),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w', encoding='utf-8') as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print()
        print('results written to %s' % args.json)


if __name__ == '__main__':
    main()

"""Measure printed page OCR against a real PDF's own text layer.

`eval_printed_page_pipeline.py` builds pages out of held-out test lines, which
gives exact ground truth but not a real document: one column, no headings, no
bullets, and a different typeface on every line, because the printed test set is
synthetic multi-font line renders.

A born-digital PDF -- one exported from a word processor rather than scanned --
carries the text it was made from. Rendering that page to an image, reading it
back with the OCR the app serves, and comparing against the embedded text is a
page-level measurement on a *real* document, layout and all: headings, bullets,
indentation, the lot. No hand transcription needed.

What this measures and what it does not:

  * It measures the whole printed path -- render at 300 DPI, binarize, Tesseract
    at PSM 6 -- including every line the layout analysis merges, splits or drops.
  * It is a *clean* page: a born-digital PDF has no scanner noise, no show-
    through, no camera blur. It is the easy end of real documents, and harder
    than the assembled pages only in layout.
  * Whitespace is normalised on both sides before comparing. Reading order and
    line breaks around bullets differ between a PDF's text layer and OCR output
    in ways that are not recognition errors. Punctuation is NOT normalised.

Usage:
    python scripts/eval_printed_pdf_textlayer.py path/to/document.pdf
    python scripts/eval_printed_pdf_textlayer.py doc.pdf --dump output/pdfcheck
"""

import argparse
import importlib.util
import io
import os
import re
import sys

import fitz
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import decode                      # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def load_serving_code():
    """Import `app/app.py` so the OCR call is literally the served one."""
    spec = importlib.util.spec_from_file_location(
        'sinlens_serving', os.path.join(REPO, 'app', 'app.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalise(text):
    """Collapse all runs of whitespace to one space.

    Line breaks are a layout fact, not a recognition result: the text layer
    stores a bullet's text on its own line, OCR may join it to the line above,
    and neither is a character error. Everything else is compared as-is.
    """
    return re.sub(r'\s+', ' ', text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pdf', help='a born-digital PDF (must carry a text layer)')
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--dump', default='', help='directory for rendered pages')
    args = ap.parse_args()

    serving = load_serving_code()
    doc = fitz.open(args.pdf)

    print('document           : %s (%d pages)' % (os.path.basename(args.pdf),
                                                  doc.page_count))
    print('printed model      : %s' % serving.PRINTED_MODEL_NAME)
    print('decoded as served  : preprocess_image + run_ocr, PSM 6, %d DPI\n' % args.dpi)

    if args.dump:
        os.makedirs(args.dump, exist_ok=True)

    preds, refs = [], []
    for i, page in enumerate(doc, 1):
        truth = normalise(page.get_text())
        if not truth:
            print('page %2d  skipped -- no text layer on this page' % i)
            continue

        mat = fitz.Matrix(args.dpi / 72, args.dpi / 72)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        image = Image.open(io.BytesIO(pix.tobytes('png')))

        text = serving.run_ocr(serving.preprocess_image(image))
        if not text:
            text = serving.run_ocr(image)
        got = normalise(text)

        preds.append(got)
        refs.append(truth)

        page_cer = decode.levenshtein(got, truth) / max(1, len(truth))
        print('page %2d  %5d ref chars  %5d read  CER %6.2f%%'
              % (i, len(truth), len(got), page_cer * 100))

        if args.dump:
            image.save(os.path.join(args.dump, 'page%02d.png' % i))
            with open(os.path.join(args.dump, 'page%02d_ocr.txt' % i),
                      'w', encoding='utf-8') as f:
                f.write(text)
            with open(os.path.join(args.dump, 'page%02d_truth.txt' % i),
                      'w', encoding='utf-8') as f:
                f.write(page.get_text())

    doc.close()
    if not refs:
        raise SystemExit('no page carried a text layer -- this PDF is a scan, '
                         'so there is no ground truth to compare against')

    total = decode.cer(preds, refs)
    print('\n' + '=' * 64)
    print('pages compared     : %d  (%d reference characters)'
          % (len(refs), sum(len(r) for r in refs)))
    print('  CER, full page   :  %6.2f%%   -> %6.2f%% character accuracy'
          % (total * 100, (1 - total) * 100))
    print('=' * 64)
    print('\nBorn-digital PDF: real layout, but no scanner noise or blur.')
    print('Whitespace normalised on both sides; punctuation is not.')


if __name__ == '__main__':
    main()

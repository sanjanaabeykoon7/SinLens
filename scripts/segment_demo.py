"""Run page segmentation on a real image or PDF and dump what it saw.

Segmentation failures are obvious in a picture and invisible in a CER number,
so look at the overlay before blaming the recogniser. Use this on real scans
and phone photos -- the synthetic pages in eval_page_pipeline.py cannot tell
you how the detector handles ruled paper, show-through, or uneven lighting.

    python scripts/segment_demo.py page.jpg
    python scripts/segment_demo.py notes.pdf --out output/segdemo --read

Writes <name>_boxes.png (numbered detections, blue = paragraph break) and, with
--crops, every line crop it would send to the recogniser.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import segment as seg   # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), '..')
CHECKPOINTS = os.path.join(REPO, 'output/checkpoints/handwritten')


def load_pages(path, dpi, max_pages):
    if path.lower().endswith('.pdf'):
        return seg.pdf_to_images(path, dpi=dpi, max_pages=max_pages)
    from PIL import Image
    return [Image.open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', help='image or PDF')
    ap.add_argument('--out', default='output/segdemo')
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--max-pages', type=int, default=None)
    ap.add_argument('--crops', action='store_true', help='also write line crops')
    ap.add_argument('--read', action='store_true', help='run the recogniser too')
    args = ap.parse_args()

    if not os.path.exists(args.path):
        sys.exit(f'no such file: {args.path}')
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.path))[0]

    recognizer = None
    if args.read:
        from sinlens import infer
        recognizer = infer.load_best_available(CHECKPOINTS)
        if recognizer is None:
            sys.exit(f'no handwritten checkpoint in {CHECKPOINTS}')

    for i, image in enumerate(load_pages(args.path, args.dpi, args.max_pages), 1):
        layout = seg.segment_page(image)
        per_line = seg.crop_lines(layout)
        split = sum(1 for box, _ in per_line if box.parts > 1)

        print(f'page {i}: {image.size[0]}x{image.size[1]}  '
              f'deskewed {layout.skew_deg:+.2f}deg  '
              f'{len(layout.lines)} lines' + (f', {split} split to fit' if split else ''))

        overlay = os.path.join(args.out, f'{stem}_p{i:02d}_boxes.png')
        seg.render_boxes(layout).save(overlay)
        print(f'  {overlay}')

        if args.crops:
            crop_dir = os.path.join(args.out, f'{stem}_p{i:02d}_lines')
            os.makedirs(crop_dir, exist_ok=True)
            for j, (_, pieces) in enumerate(per_line, 1):
                for k, piece in enumerate(pieces):
                    suffix = f'_{k}' if len(pieces) > 1 else ''
                    piece.save(os.path.join(crop_dir, f'line{j:02d}{suffix}.png'))
            print(f'  {crop_dir}/')

        if recognizer is not None:
            from sinlens import page as pg
            result = pg.recognize_layout(recognizer, layout)
            out_txt = os.path.join(args.out, f'{stem}_p{i:02d}.txt')
            with open(out_txt, 'w', encoding='utf-8') as f:
                f.write(result.text)
            print(f'  {out_txt}  ({result.summary()})')

    print('\nOpen the *_boxes.png files. Every text line should have exactly one\n'
          'box around it. Boxes spanning two lines mean deskew was off; two\n'
          'boxes on one line mean the diacritic merge needs loosening.')


if __name__ == '__main__':
    main()

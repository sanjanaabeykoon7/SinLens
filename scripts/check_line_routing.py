"""Every held-out test line must still be routed to the single-line path.

`page.recognize_auto` segments first and then decides whether the upload is a
page or one already-cropped line. Sending a cropped line down the page path
costs about five CER points (22.76% direct vs 27.99% via segmentation over 80
test lines), so the routing rule has to stay at zero misroutes on the 227 test
crops. Any change to line detection can move it -- detecting more bands inside
a crop is exactly what makes `looks_like_page` say "page" -- so this script is
the guard to run alongside `eval_page_pipeline.py`.

Usage:
    python scripts/check_line_routing.py
"""

import csv
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import page as pg              # noqa: E402
from sinlens import segment as seg          # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), '..')
TEST_LABELS = os.path.join(REPO, 'data/test/hw_labels.csv')
TEST_IMAGES = os.path.join(REPO, 'data/test/handwritten')


def main():
    with open(TEST_LABELS, encoding='utf-8') as f:
        names = [r['file_name'] for r in csv.DictReader(f)]

    misrouted, checked = [], 0
    for name in names:
        path = os.path.join(TEST_IMAGES, name + '.png')
        if not os.path.exists(path):
            continue
        checked += 1
        img = Image.open(path)
        layout = seg.segment_page(img)
        if pg.looks_like_page(layout, img):
            misrouted.append((name, img.size, len(layout.lines),
                              [b.h for b in layout.lines]))

    print('checked            : %d cropped test lines' % checked)
    print('routed to the page : %d' % len(misrouted))
    for name, size, n, heights in misrouted[:20]:
        print('  %-28s %sx%s  %d bands  heights %s'
              % (name, size[0], size[1], n, heights))
    return 1 if misrouted else 0


if __name__ == '__main__':
    sys.exit(main())

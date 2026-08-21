"""Page-level handwritten OCR: segment, recognise every line, stitch back.

`sinlens.segment` finds the lines and `sinlens.infer.Recognizer` reads one, but
neither knows about the other. This module is the seam, and it is where the
decisions about *text* rather than pixels live: what a line break means, what a
paragraph break means, and what to do with a line the recogniser refused.

One measured result shapes the whole design. Sending an already-cropped single
line through the page pipeline makes it *worse* -- 22.76% CER direct vs 27.99%
via segmentation, over 80 held-out test lines. Deskewing a lone line rotates it
by its own baseline tilt, which the model was trained to tolerate; re-detecting
its box trims the margins the model expects; and 4 of the 80 got split into two
lines that were then read separately. So the entry point is `recognize_auto`,
which segments first and takes the direct path when the page turns out to hold
a single line. Uploads are not all pages, and treating them as if they were
costs five CER points.
"""

from dataclasses import dataclass

from . import segment as seg


@dataclass
class PageResult:
    text: str
    n_lines: int
    n_empty: int          # lines detected but decoded to nothing
    n_split: int          # lines that had to be cut to fit the input width
    skew_deg: float
    single_line: bool = False

    def summary(self):
        if self.single_line:
            parts = ['single line']
            if self.n_split:
                parts.append(f'{self.n_split} split to fit')
            return ', '.join(parts)
        parts = [f'{self.n_lines} lines', f'deskewed {self.skew_deg:+.1f}deg']
        if self.n_split:
            parts.append(f'{self.n_split} split to fit')
        if self.n_empty:
            parts.append(f'{self.n_empty} blank')
        return ', '.join(parts)


def recognize_line(recognizer, img, on_progress=None):
    """Read one already-cropped line, splitting it if it is too wide to fit.

    The split is the only thing this adds over calling the recogniser directly,
    and it matters: an over-wide line is otherwise refused outright and scores
    100% error. On the page benchmark, splitting alone was worth 2.86 CER.
    """
    _report(on_progress, 'reading', 0, 1)
    mask = seg.binarize(seg.to_gray(img))
    pieces = seg.split_to_fit(img, mask)
    parts = recognizer.recognize_batch(pieces)
    text = ' '.join(p for p in parts if p).strip()
    return PageResult(text, 1, 0 if text else 1, len(pieces) - 1, 0.0, single_line=True)


def _report(on_progress, stage, done=0, total=0):
    """Call a progress callback, if one was given, without letting it break OCR.

    Progress reporting is a UI concern. A callback that raises -- a closed
    client connection, most likely -- must not take the recognition down with
    it, because the caller may still want the finished text.
    """
    if on_progress is None:
        return
    try:
        on_progress(stage, done, total)
    except Exception:
        pass


def recognize_layout(recognizer, layout, batch_size=16, on_progress=None):
    """Read every line of an already-segmented page.

    `on_progress(stage, done, total)` is optional and purely observational; when
    it is None this behaves exactly as it did before.
    """
    per_line = seg.crop_lines(layout)
    if not per_line:
        return PageResult('', 0, 0, 0, layout.skew_deg)

    # Flatten to one list so batching spans line boundaries, then regroup: a
    # 30-line page is otherwise 30 forward passes of batch 1, where the
    # per-call overhead dominates the actual compute.
    flat, owner = [], []
    for i, (_, pieces) in enumerate(per_line):
        for piece in pieces:
            flat.append(piece)
            owner.append(i)

    _report(on_progress, 'reading', 0, len(per_line))

    texts = []
    for start in range(0, len(flat), batch_size):
        texts.extend(recognizer.recognize_batch(flat[start:start + batch_size]))
        # `owner` maps pieces back to lines, so this counts finished *lines*,
        # which is what the UI shows -- not pieces, which the user never sees.
        done = owner[min(len(texts), len(owner) - 1)] + 1 if texts else 0
        _report(on_progress, 'reading', min(done, len(per_line)), len(per_line))

    grouped = [[] for _ in per_line]
    for owner_idx, text in zip(owner, texts):
        grouped[owner_idx].append(text)

    lines, n_empty = [], 0
    for (box, pieces), parts in zip(per_line, grouped):
        # Pieces were cut at a word gap, so a space is the right join.
        line = ' '.join(p for p in parts if p).strip()
        if not line:
            n_empty += 1
            continue
        if box.para_break and lines:
            lines.append('')
        lines.append(line)

    return PageResult(
        text='\n'.join(lines),
        n_lines=len(per_line),
        n_empty=n_empty,
        n_split=sum(1 for box, _ in per_line if box.parts > 1),
        skew_deg=layout.skew_deg,
    )


def recognize_page(recognizer, img, do_deskew=True, batch_size=16, on_progress=None):
    """Read a full page image, always via segmentation."""
    _report(on_progress, 'segmenting')
    layout = seg.segment_page(img, do_deskew=do_deskew)
    _report(on_progress, 'detected', 0, len(layout.lines))
    return recognize_layout(recognizer, layout, batch_size=batch_size,
                            on_progress=on_progress)


# A detected line taller than this fraction of the image is evidence the image
# is a single line, not a page: on a page of N lines each line is roughly 1/2N
# of the height, whereas a crop misread as two lines yields bands that each
# take up half of it.
PAGE_LINE_HEIGHT_FRAC = 0.4

# Tallest detected line, as a multiple of the median, still consistent with a
# page. Generous: ascenders and descenders make real lines uneven.
PAGE_LINE_HEIGHT_CONSISTENCY = 3.0


def looks_like_page(layout, img):
    """Is this upload a document page, or an already-cropped single line?

    Line *count* alone is not enough. Sinhala diacritics still occasionally
    fragment a crop into two bands, and misrouting a line into the page path is
    expensive -- the 16 crops that used to fragment scored 246% CER once each
    band was transcribed as its own line. Requiring the lines to be short
    relative to the image adds a geometric check that fragments fail and real
    pages pass comfortably.
    """
    if len(layout.lines) < 2:
        return False
    height = layout.image.size[1]
    heights = sorted(b.h for b in layout.lines)
    median_h = heights[len(heights) // 2]
    if median_h > PAGE_LINE_HEIGHT_FRAC * height:
        return False
    # Lines on a real page are all about as tall as each other. When one band
    # towers over the median, the small ones are specks or diacritic strips and
    # the tall one is the actual single line of text -- the shape that made
    # image_1246 (2879x385, bands of 21/21/26/201/25 px) route to the page path
    # and cost 2.8 CER points on its own.
    return heights[-1] <= PAGE_LINE_HEIGHT_CONSISTENCY * median_h


def recognize_auto(recognizer, img, batch_size=16, on_progress=None):
    """Read an upload without being told whether it is a line or a page.

    Segments first, then decides. A single line goes down the direct path on
    the *original* image -- not the deskewed, re-cropped one, which is what
    costs accuracy on lines that were already cropped.
    """
    _report(on_progress, 'segmenting')
    layout = seg.segment_page(img)
    if not looks_like_page(layout, img):
        return recognize_line(recognizer, img, on_progress=on_progress)
    _report(on_progress, 'detected', 0, len(layout.lines))
    return recognize_layout(recognizer, layout, batch_size=batch_size,
                            on_progress=on_progress)


def recognize_pdf(recognizer, path, dpi=300, max_pages=None, on_progress=None,
                  **kwargs):
    """Read every page of a PDF. Returns (text, [PageResult per page])."""
    _report(on_progress, 'rendering')
    pages = seg.pdf_to_images(path, dpi=dpi, max_pages=max_pages)

    results = []
    for i, image in enumerate(pages, 1):
        # One 3-argument contract everywhere. A 'page' event says which page is
        # starting; the line events that follow belong to it, and the caller
        # composes the wording. No signature sniffing.
        _report(on_progress, 'page', i, len(pages))
        results.append(recognize_page(recognizer, image,
                                      on_progress=on_progress, **kwargs))

    chunks = []
    for i, result in enumerate(results, 1):
        if result.text:
            chunks.append(f'--- Page {i} ---\n{result.text}')
    return '\n\n'.join(chunks), results

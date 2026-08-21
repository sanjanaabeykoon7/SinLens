"""Page-level handwritten OCR: segment, recognise every line, stitch back.

`sinlens.segment` finds the lines and `sinlens.infer.Recognizer` reads one, but
neither knows about the other. This module is the seam, and it is where the
decisions about *text* rather than pixels live: what a line break means, what a
paragraph break means, and what to do with a line the recogniser refused.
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

    def summary(self):
        parts = [f'{self.n_lines} lines', f'deskewed {self.skew_deg:+.1f}deg']
        if self.n_split:
            parts.append(f'{self.n_split} split to fit')
        if self.n_empty:
            parts.append(f'{self.n_empty} blank')
        return ', '.join(parts)


def recognize_page(recognizer, img, do_deskew=True, batch_size=16):
    """Read a full page image. Returns a PageResult.

    Every crop on the page goes through the recogniser in batches rather than
    one at a time: a 30-line page is 30 forward passes of batch 1 otherwise,
    and the per-call overhead dominates the actual compute.
    """
    layout = seg.segment_page(img, do_deskew=do_deskew)
    per_line = seg.crop_lines(layout)
    if not per_line:
        return PageResult('', 0, 0, 0, layout.skew_deg)

    # Flatten to one list so batching spans line boundaries, then regroup.
    flat, owner = [], []
    for i, (_, pieces) in enumerate(per_line):
        for piece in pieces:
            flat.append(piece)
            owner.append(i)

    texts = []
    for start in range(0, len(flat), batch_size):
        texts.extend(recognizer.recognize_batch(flat[start:start + batch_size]))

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


def recognize_pdf(recognizer, path, dpi=300, max_pages=None, **kwargs):
    """Read every page of a PDF. Returns (text, [PageResult per page])."""
    pages = seg.pdf_to_images(path, dpi=dpi, max_pages=max_pages)
    results = [recognize_page(recognizer, page, **kwargs) for page in pages]

    chunks = []
    for i, result in enumerate(results, 1):
        if result.text:
            chunks.append(f'--- Page {i} ---\n{result.text}')
    return '\n\n'.join(chunks), results

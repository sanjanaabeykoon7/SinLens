"""Full-page → text-line segmentation for the handwritten path.

The CRNN reads one line at a time and refuses anything that does not fit in
MAX_WIDTH pixels at 64px tall (a 16:1 aspect ratio). A scanned A4 handwritten
page is neither: it is many lines, and a single line on it is routinely 25:1.
This module turns a page into crops the recogniser will actually accept.

Pipeline
--------
1. `deskew`      — projection-variance search, ±6°. Line detection by row
                   profile fails completely on a 3° skew because adjacent lines
                   smear into each other, so this runs first, not as polish.
2. `binarize`    — adaptive threshold; handles phone photos with uneven light,
                   which global Otsu turns into half a black page.
3. `detect_lines`— row projection to find candidate bands, then connected
                   components to fix the bands' extents. The profile alone
                   clips ascenders and descenders; components alone merge
                   lines joined by a single descender. Together they behave.
4. `split_to_fit`— cuts an over-wide line at its widest inter-word gaps until
                   every piece fits MAX_WIDTH. Without this, long lines are
                   silently dropped by the recogniser: 2 of the 227 held-out
                   *pre-cropped* test lines already exceeded the limit, and a
                   full-page line is far longer than those.

Everything here is classical CV — no training, no weights, no download. That
is deliberate: it has to run on the same laptop as the Flask app, and there is
no line-level bounding-box ground truth in this project to train a detector on
or to evaluate one against.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from .preprocess import IMG_HEIGHT, MAX_WIDTH

# A line is accepted by the recogniser iff width/height <= this after resizing
# to IMG_HEIGHT. Derived, not chosen, so it tracks preprocess.py automatically.
MAX_ASPECT = MAX_WIDTH / IMG_HEIGHT

# Working resolution for skew search. Skew angle is scale-invariant, and the
# search is ~50 rotations, so doing it on a 1000px-wide copy of a 2500px scan
# costs a fraction of a second instead of several.
SKEW_WORK_WIDTH = 1000
SKEW_RANGE_DEG = 6.0


@dataclass
class LineBox:
    """One detected text line, in pixel coordinates on the deskewed page."""

    x: int
    y: int
    w: int
    h: int
    para_break: bool = False   # unusually large vertical gap before this line
    parts: int = 1             # pieces this line was split into to fit

    @property
    def box(self):
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass
class PageLayout:
    """Result of segmenting one page."""

    image: Image.Image                     # deskewed, still the original mode
    lines: list = field(default_factory=list)
    skew_deg: float = 0.0

    def __len__(self):
        return len(self.lines)


# ------------------------------------------------------------------ input ---

def pdf_to_images(path, dpi=300, max_pages=None):
    """Render a PDF to PIL images. 300 DPI matches the scan resolution the
    handwritten training crops came from."""
    import fitz

    doc = fitz.open(path)
    try:
        pages = range(len(doc) if max_pages is None else min(max_pages, len(doc)))
        out = []
        for i in pages:
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = doc[i].get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)
            # pix.n is the channel count; asking for csRGB without alpha gives 3,
            # but a page with a transparency group has been known to return 4,
            # and frombytes with the wrong mode silently produces a sheared image.
            mode = 'RGBA' if pix.n == 4 else 'RGB'
            out.append(Image.frombytes(mode, (pix.width, pix.height), pix.samples)
                       .convert('RGB'))
        return out
    finally:
        doc.close()


def to_gray(img):
    """PIL image or ndarray -> uint8 grayscale ndarray."""
    if isinstance(img, Image.Image):
        return np.array(img.convert('L'))
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


# ------------------------------------------------------------------ skew ----

def estimate_skew(gray, limit=SKEW_RANGE_DEG):
    """Angle in degrees that, when rotated *out*, makes rows of text horizontal.

    Rotates the ink mask over a range of angles and keeps the one whose row
    ink-projection has the most gradient energy. When lines are horizontal the
    profile is a square-ish comb -- flat zero between lines, a sharp rise at
    each -- so the edges are steep. Coarse pass at 1 degree, refined at 0.05.

    Sum of squared row-to-row differences rather than the more common variance
    of the profile: measured on assembled pages of held-out lines, gradient
    energy halves the mean error (0.40 deg vs 0.76). Variance is maximised by
    any uneven profile, including the smeared one a wrong angle produces;
    gradient energy specifically rewards *sharp* line boundaries.

    Preferred over Hough or minAreaRect because it optimises exactly the signal
    `detect_lines` consumes, and it degrades gracefully on sparse pages instead
    of latching onto one long ruled line.
    """
    scale = min(1.0, SKEW_WORK_WIDTH / max(1, gray.shape[1]))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = (binarize(small, min_blob=0) > 0).astype(np.float32)

    # Crop to the ink, then pad by more than any rotation in range can push out.
    # Both steps matter: wide white margins flatten the signal, and rotating in
    # a fixed-size frame shears content off the corners, so the amount of ink
    # being scored changes with the angle and the search drifts toward whichever
    # angle happens to discard the least.
    ys, xs = np.nonzero(ink)
    if len(ys) < 50:
        return 0.0
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    pad = int(np.ceil(max(h, w) * math.sin(math.radians(limit)))) + 2
    ink = cv2.copyMakeBorder(ink, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    ih, iw = ink.shape

    def score(angle):
        m = cv2.getRotationMatrix2D((iw / 2, ih / 2), angle, 1.0)
        rot = cv2.warpAffine(ink, m, (iw, ih), flags=cv2.INTER_LINEAR, borderValue=0.0)
        return float((np.diff(rot.sum(axis=1)) ** 2).sum())

    coarse = max(np.arange(-limit, limit + 0.5, 1.0), key=score)
    fine = max(np.arange(coarse - 1.0, coarse + 1.025, 0.05), key=score)
    return float(fine)


def residual_skew(mask, boxes, min_width_frac=0.25, min_columns=20):
    """Leftover skew, measured from the slope of the detected lines themselves.

    The projection search is weakly constrained by short lines -- rotating a
    150px-wide line by a degree moves it 3px, so it barely votes -- and on a
    page of mostly short lines the estimate can be a degree or more off. The
    lines that *are* long carry almost all the angular information, so once
    they have been found, fitting their ink centroids directly is both cheaper
    and sharper than another global search.

    Returns degrees to pass to `rotate` to remove the remaining tilt.
    """
    page_w = mask.shape[1]
    slopes, weights = [], []
    for b in boxes:
        if b.w < min_width_frac * page_w:
            continue
        sub = (mask[b.y:b.y + b.h, b.x:b.x + b.w] > 0)
        columns = sub.sum(axis=0)
        xs = np.nonzero(columns)[0]
        if len(xs) < min_columns:
            continue
        rows = np.arange(sub.shape[0])[:, None]
        centroid_y = (rows * sub).sum(axis=0) / np.maximum(columns, 1)
        x, y = xs.astype(np.float64), centroid_y[xs]
        if x.std() < 1.0:
            continue
        slopes.append(float(np.polyfit(x, y, 1)[0]))
        weights.append(float(b.w))

    if not slopes:
        return 0.0
    slope = float(np.average(slopes, weights=weights))
    # y grows downward, and `rotate` takes counter-clockwise degrees in that
    # frame, so a line drifting down to the right is removed by a positive angle.
    return math.degrees(math.atan(slope))


def rotate(img, angle_deg, fill=255):
    """Rotate about the centre, expanding the canvas so nothing is clipped."""
    if abs(angle_deg) < 0.05:
        return img
    arr = np.array(img) if isinstance(img, Image.Image) else img
    h, w = arr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += new_w / 2 - w / 2
    m[1, 2] += new_h / 2 - h / 2
    border = (fill,) * (arr.shape[2] if arr.ndim == 3 else 1)
    out = cv2.warpAffine(arr, m, (new_w, new_h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return Image.fromarray(out) if isinstance(img, Image.Image) else out


def deskew(img):
    """Returns (deskewed image, angle applied in degrees)."""
    angle = estimate_skew(to_gray(img))
    return rotate(img, angle), angle


# -------------------------------------------------------------- binarize ----

def binarize(gray, block=51, c=15, min_blob=6):
    """uint8 grayscale -> uint8 mask, 255 where ink.

    Adaptive rather than global Otsu: a phone photo of a page has a brightness
    gradient across it, and Otsu picks one threshold that floods the dark half
    with false ink and erases the light half.
    """
    block = max(3, block | 1)   # cv2 requires odd
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, c)

    # Drop pepper noise; adaptive thresholding manufactures a lot of it on
    # paper texture, and it corrupts both the row profile and the components.
    if min_blob > 1:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_blob
        keep[0] = False                      # label 0 is background
        mask = np.where(keep[labels], 255, 0).astype(np.uint8)
    return mask


# --------------------------------------------------------- line detection ---

def _profile_bands(mask, min_height):
    """Candidate line bands as (top, bottom) row ranges, from the row profile."""
    profile = (mask > 0).sum(axis=1).astype(np.float32)
    if profile.max() == 0:
        return []

    # Smooth over a few rows so a gap of one blank row inside a line -- common
    # where a writer lifts the pen -- does not split it in two.
    k = max(3, int(round(mask.shape[0] * 0.004)) | 1)
    profile = cv2.blur(profile.reshape(-1, 1), (1, k)).ravel()

    ink_rows = profile[profile > 0]
    thresh = max(1.0, 0.25 * float(np.mean(ink_rows)))

    bands, start = [], None
    for y, value in enumerate(profile):
        if value > thresh and start is None:
            start = y
        elif value <= thresh and start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, len(profile)))

    return [b for b in bands if b[1] - b[0] >= min_height]


def detect_lines(mask, min_height_frac=0.004, min_ink_frac=0.08):
    """Detect text lines in an ink mask. Returns LineBox list, top to bottom.

    Two-stage on purpose. The row profile finds *where* lines are but clips the
    ascenders and descenders that poke above and below the dense body of the
    line, and Sinhala has plenty of both. Connected components have the true
    extents but a single descender touching the line below merges them. So:
    bands from the profile decide the grouping, components decide the geometry.
    """
    page_h, page_w = mask.shape
    min_height = max(4, int(page_h * min_height_frac))
    bands = _profile_bands(mask, min_height)
    if not bands:
        return []

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # Assign each component to the band it overlaps most. A tall descender that
    # spans two bands lands in the one holding the bulk of it.
    assigned = {i: [] for i in range(len(bands))}
    for label in range(1, n):
        x, y, w, h, area = stats[label]
        best_band, best_overlap = None, 0
        for i, (top, bottom) in enumerate(bands):
            overlap = min(y + h, bottom) - max(y, top)
            if overlap > best_overlap:
                best_band, best_overlap = i, overlap
        if best_band is not None:
            assigned[best_band].append((x, y, w, h, area))

    # Noise threshold relative to the page's own lines, not to its area. An
    # absolute or area-scaled floor rejects short genuine lines -- a two-word
    # line on a large page carries a tiny fraction of the page's ink but is
    # still text, and that is exactly what an area-scaled rule throws away.
    ink_per_band = {i: sum(c[4] for c in comps) for i, comps in assigned.items() if comps}
    if not ink_per_band:
        return []
    min_ink = max(20.0, min_ink_frac * float(np.median(list(ink_per_band.values()))))

    boxes = []
    for i, components in assigned.items():
        if not components:
            continue
        if ink_per_band[i] < min_ink:
            continue                       # a speck or a stray mark, not a line
        x0 = min(c[0] for c in components)
        y0 = min(c[1] for c in components)
        x1 = max(c[0] + c[2] for c in components)
        y1 = max(c[1] + c[3] for c in components)
        if y1 - y0 < min_height:
            continue
        boxes.append(LineBox(x0, y0, x1 - x0, y1 - y0))

    boxes.sort(key=lambda b: (b.y, b.x))
    # Merge fragments, cut blocks the merge could not have known about, then
    # merge again: splitting a block at its valleys can shear a descender
    # strip off the line above it, which is exactly what the fragment rule
    # exists to reunite.
    boxes = _split_tall_boxes(mask, _merge_overlapping(boxes), min_height)
    return _mark_paragraphs(_merge_overlapping(boxes))


# A box this many times taller than the page's median line is not one line of
# text. Real lines vary -- ascenders, descenders, a line of short glyphs -- but
# a box three times the median is a block of lines that never came apart.
TALL_BOX_FACTOR = 2.2

# Inside such a block, a row carrying less than this fraction of the block's own
# mean ink is the gap between two lines rather than a thin part of one.
VALLEY_FRAC = 0.45

# Two runs of ink separated by a valley are either two lines of text or the top
# and bottom edges of one thick shape -- a solid bar binarizes to its outline,
# so its hollow middle reads as a gap. What tells them apart is not the size of
# the gap but whose ink it is: the edges of one shape are one component, whereas
# two lines of text are made of different ones. When components common to both
# runs carry more than this share of the ink on both sides, the two runs are one
# object and the valley between them is not a line break.
SAME_SHAPE_SHARE = 0.5

# Splitting only ever helps a page, and it can only hurt a cropped line: cutting
# a crop into bands sends it down the page path, which costs about five CER
# points. So the splitter runs on images big enough to be a page at all -- A4 at
# 100 DPI is 850x1100, while the test crops that were misrouted were 269x127 and
# 292x94. Small images keep exactly the behaviour they had before.
PAGE_MIN_SHORT_SIDE = 400

# How many times to re-examine what the splitter produced. A block of six lines
# does not always come apart in one pass.
SPLIT_PASSES = 3


def _ink_box(mask, box):
    """Shrink a box to the ink actually inside it. None if there is none."""
    sub = mask[box.y:box.y + box.h, box.x:box.x + box.w]
    rows = np.flatnonzero((sub > 0).any(axis=1))
    cols = np.flatnonzero((sub > 0).any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return LineBox(box.x + int(cols[0]), box.y + int(rows[0]),
                   int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))


def _runs_are_one_shape(labels, run_a, run_b, share=SAME_SHAPE_SHARE):
    """Do these two runs of ink belong to the same object?

    Counted in pixels, not components: a descender from the line above reaches
    into the line below and makes one component out of two lines, but it is a
    thin stroke and carries almost none of either line's ink. The edges of a
    single thick shape, by contrast, are the same component through and through.
    """
    top = labels[run_a[0]:run_a[1]]
    bottom = labels[run_b[0]:run_b[1]]
    top_ids, top_counts = np.unique(top[top > 0], return_counts=True)
    bot_ids, bot_counts = np.unique(bottom[bottom > 0], return_counts=True)
    if top_ids.size == 0 or bot_ids.size == 0:
        return False

    shared = np.intersect1d(top_ids, bot_ids, assume_unique=True)
    if shared.size == 0:
        return False
    top_share = top_counts[np.isin(top_ids, shared)].sum() / top_counts.sum()
    bot_share = bot_counts[np.isin(bot_ids, shared)].sum() / bot_counts.sum()
    return top_share > share and bot_share > share


def _cut_tall_box(mask, box, min_height):
    """Cut one over-tall box at the valleys in its own row profile.

    The page-wide profile threshold is a single number for the whole page, and
    on real handwriting that is not enough: long ascenders and descenders keep
    the profile above it right across the gap between two lines, and the
    components then chain what is left -- on a phone scan of a notebook page, a
    quarter of the components spanned more than one line and six lines came
    back as a single box 879px tall.

    Measuring again *inside* the block, against the block's own mean, puts the
    threshold where the valleys are. The cuts are made at the middle of each
    valley, so ascenders and descenders stay with the line they belong to
    instead of being trimmed off at the ink boundary.
    """
    sub = mask[box.y:box.y + box.h, box.x:box.x + box.w]
    profile = (sub > 0).sum(axis=1).astype(np.float32)
    k = max(3, int(round(box.h * 0.02)) | 1)
    profile = cv2.blur(profile.reshape(-1, 1), (1, k)).ravel()
    ink = profile[profile > 0]
    if ink.size == 0:
        return [box]
    thresh = VALLEY_FRAC * float(np.mean(ink))

    # Runs of ink rows are the lines; the valleys between them are where to cut.
    runs, start = [], None
    for i, value in enumerate(profile):
        if value > thresh and start is None:
            start = i
        elif value <= thresh and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(profile)))
    runs = [r for r in runs if r[1] - r[0] >= min_height]
    if len(runs) < 2:
        return [box]

    # Cut only between runs made of different ink. `_runs_are_one_shape` is what
    # keeps this from slicing a single thick stroke, or a bar, across its hollow
    # middle -- a mistake the row profile alone cannot see.
    _, labels = cv2.connectedComponents(sub, connectivity=8)

    cuts = [0]
    for a, b in zip(runs, runs[1:]):
        if not _runs_are_one_shape(labels, a, b):
            cuts.append((a[1] + b[0]) // 2)
    if len(cuts) == 1:
        return [box]
    cuts.append(box.h)

    out = []
    for top, bottom in zip(cuts, cuts[1:]):
        piece = _ink_box(mask, LineBox(box.x, box.y + top, box.w, bottom - top))
        if piece is not None and piece.h >= min_height:
            out.append(piece)
    return out or [box]


def _split_tall_boxes(mask, boxes, min_height):
    """Re-cut boxes that are far taller than the page's own typical line.

    Only boxes that stand out against their own page are touched, so a page the
    first pass already got right comes through untouched -- which is what keeps
    the synthetic page benchmark where it was.
    """
    if not boxes or min(mask.shape) < PAGE_MIN_SHORT_SIDE:
        return boxes

    for _ in range(SPLIT_PASSES):
        heights = sorted(b.h for b in boxes)
        median_h = heights[(len(heights) - 1) // 2]
        limit = TALL_BOX_FACTOR * median_h

        out, changed = [], False
        for b in boxes:
            # With a single box there is no page median to stand out from -- and
            # that is the worst case, not a safe one: a page whose every line
            # chained together arrives here as one box. Always look inside it.
            # The valley-shape test below is what says whether it is a block of
            # lines or one thick shape, and the merge that follows reunites a
            # crop that was only ever one line.
            if len(boxes) == 1 or b.h > limit:
                pieces = _cut_tall_box(mask, b, min_height)
                changed = changed or len(pieces) > 1
                out.extend(pieces)
            else:
                out.append(b)
        boxes = sorted(out, key=lambda b: (b.y, b.x))
        if not changed:
            break
    return boxes


def _merge_overlapping(boxes, overlap_frac=0.2, thin_frac=0.55, near_frac=0.15):
    """Reunite bands that the row profile split out of a single text line.

    Sinhala stacks vowel signs well above and below the body of the line, and
    the profile frequently reads that upper strip as its own band: on the page
    benchmark it turned 80 true lines into 87 detections, and on tight
    single-line crops it fragmented 16 of 227 into two or three "lines" that
    were then transcribed separately, scoring 246% CER.

    Two tests, because the fragments show up in two shapes:

    * they overlap vertically at all worth speaking of -- measured gaps between
      a diacritic strip and its body were mostly *negative*; or
    * one is much thinner than the other and sits right against it. A diacritic
      strip is a quarter the height of the body it belongs to, whereas two real
      text lines are about as tall as each other.

    Both conditions are needed, and `near_frac` has to stay small. Line boxes
    are cropped to their ink, so a line of short glyphs is genuinely half the
    height of one with ascenders, and the thinness test alone fires between two
    real neighbours. At `near_frac=0.6` that chained across whole pages and
    collapsed 8 lines into 2. Measured diacritic gaps are negative or a couple
    of pixels; real line gaps run about half a line height. 0.15 sits between.
    """
    if not boxes:
        return boxes
    merged = [boxes[0]]
    for b in boxes[1:]:
        prev = merged[-1]
        overlap = min(prev.y + prev.h, b.y + b.h) - max(prev.y, b.y)
        tall, short = max(prev.h, b.h), min(prev.h, b.h)
        is_fragment = short < thin_frac * tall and -overlap < near_frac * tall
        if overlap > overlap_frac * short or is_fragment:
            x0, y0 = min(prev.x, b.x), min(prev.y, b.y)
            x1 = max(prev.x + prev.w, b.x + b.w)
            y1 = max(prev.y + prev.h, b.y + b.h)
            merged[-1] = LineBox(x0, y0, x1 - x0, y1 - y0)
        else:
            merged.append(b)
    return merged


def _mark_paragraphs(boxes, factor=1.6):
    """Flag lines preceded by a gap well above the page's typical line gap."""
    if len(boxes) < 3:
        return boxes
    gaps = [boxes[i].y - (boxes[i - 1].y + boxes[i - 1].h) for i in range(1, len(boxes))]
    typical = float(np.median(gaps))
    if typical <= 0:
        return boxes
    for i, gap in enumerate(gaps, start=1):
        boxes[i].para_break = gap > factor * typical
    return boxes


# ------------------------------------------------------ fitting the model ---

def _gap_runs(colprofile):
    """(start, end, width) for every run of ink-free columns."""
    runs, start = [], None
    for x, value in enumerate(colprofile):
        if value == 0 and start is None:
            start = x
        elif value != 0 and start is not None:
            runs.append((start, x, x - start))
            start = None
    if start is not None:
        runs.append((start, len(colprofile), len(colprofile) - start))
    return runs


def find_split_columns(mask_crop, n_parts):
    """Columns at which to cut a line into `n_parts`, preferring word gaps.

    For each evenly-spaced target position, take the widest ink-free run near
    it, scoring width against distance from the target so a wide gap slightly
    off-target beats a hairline crack exactly on it. Falls back to cutting at
    the target when no gap is available -- a mid-glyph cut costs one or two
    characters, whereas not splitting at all costs the entire line.
    """
    width = mask_crop.shape[1]
    profile = (mask_crop > 0).sum(axis=0)
    gaps = [g for g in _gap_runs(profile) if g[0] > 0 and g[1] < width]

    cuts = []
    for i in range(1, n_parts):
        target = width * i / n_parts
        window = width / (2.0 * n_parts)
        best, best_score = None, 0.0
        for start, end, gw in gaps:
            centre = (start + end) / 2
            distance = abs(centre - target)
            if distance > window:
                continue
            score = gw / (1.0 + distance / max(1.0, window))
            if score > best_score:
                best, best_score = int(centre), score
        cuts.append(best if best is not None else int(target))
    return sorted(set(cuts))


def split_to_fit(crop, mask_crop, max_aspect=MAX_ASPECT, depth=0):
    """Split a line crop until every piece fits the recogniser's aspect limit.

    Returns a list of PIL crops, left to right. Pieces are re-checked because a
    word gap rarely sits at the exact midpoint, so an even split can still
    leave one half over the limit.
    """
    w, h = crop.size
    if h == 0 or w / h <= max_aspect or depth >= 4:
        return [crop]

    n_parts = max(2, math.ceil((w / h) / max_aspect))
    cuts = find_split_columns(mask_crop, n_parts)
    if not cuts:
        return [crop]

    pieces, prev = [], 0
    for cut in list(cuts) + [w]:
        if cut - prev < h // 2:            # too narrow to be real text
            continue
        piece = crop.crop((prev, 0, cut, h))
        piece_mask = mask_crop[:, prev:cut]
        pieces.extend(split_to_fit(piece, piece_mask, max_aspect, depth + 1))
        prev = cut
    return pieces or [crop]


# ------------------------------------------------------------- public API ---

def segment_page(img, do_deskew=True, pad=5, refine=True, refine_threshold=0.15):
    """Page image -> PageLayout with line boxes on the (deskewed) page.

    Deskewing runs twice when `refine` is set: a global projection search, then
    a correction measured from the long lines the first pass found. The second
    pass is what makes short-line pages work -- see `residual_skew`.
    """
    angle = 0.0
    if do_deskew:
        img, angle = deskew(img)

    mask = binarize(to_gray(img))
    boxes = detect_lines(mask)

    if do_deskew and refine and boxes:
        extra = residual_skew(mask, boxes)
        if refine_threshold < abs(extra) <= SKEW_RANGE_DEG:
            img = rotate(img, extra)
            angle += extra
            mask = binarize(to_gray(img))
            boxes = detect_lines(mask)

    page_h, page_w = mask.shape
    for b in boxes:
        b.x = max(0, b.x - pad)
        b.y = max(0, b.y - pad)
        b.w = min(page_w - b.x, b.w + 2 * pad)
        b.h = min(page_h - b.y, b.h + 2 * pad)

    return PageLayout(image=img, lines=boxes, skew_deg=angle)


def crop_lines(layout, split_wide=True):
    """PageLayout -> list of (LineBox, [PIL crops]) ready for the recogniser.

    A line yields more than one crop only when it had to be split to fit; the
    caller rejoins those pieces with a space, since the cut is at a word gap.
    """
    mask = binarize(to_gray(layout.image))
    out = []
    for box in layout.lines:
        x0, y0, x1, y1 = box.box
        crop = layout.image.crop((x0, y0, x1, y1))
        if split_wide:
            pieces = split_to_fit(crop, mask[y0:y1, x0:x1])
        else:
            pieces = [crop]
        box.parts = len(pieces)
        out.append((box, pieces))
    return out


def render_boxes(layout, color=(220, 40, 90), width=3):
    """Draw the detected boxes onto a copy of the page, for eyeballing.

    Segmentation failures are obvious in a picture and invisible in a CER
    number, so look at this before blaming the recogniser.
    """
    canvas = np.array(layout.image.convert('RGB'))
    for i, box in enumerate(layout.lines):
        x0, y0, x1, y1 = box.box
        shade = (40, 160, 220) if box.para_break else color
        cv2.rectangle(canvas, (x0, y0), (x1, y1), shade, width)
        cv2.putText(canvas, str(i + 1), (x0, max(14, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, shade, 2)
    return Image.fromarray(canvas)

"""Tests for page segmentation and the line/page routing decision.

These guard the two failures that were expensive to find by hand: bands of one
text line being read as separate lines (which cost 246% CER on the crops it hit)
and over-wide lines being dropped instead of split (a silent 100% error per
line, because the recogniser returns '' rather than raising).
"""

import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import page as pg              # noqa: E402
from sinlens import segment as seg          # noqa: E402
from sinlens.preprocess import IMG_HEIGHT, MAX_WIDTH   # noqa: E402


def make_page(n_lines=6, line_h=60, gap=40, width=900, margin=50, ink_h=None):
    """A synthetic page of solid bars standing in for text lines."""
    ink_h = ink_h or line_h
    height = margin * 2 + n_lines * line_h + (n_lines - 1) * gap
    arr = np.full((height, width), 255, np.uint8)
    boxes = []
    y = margin
    for _ in range(n_lines):
        arr[y:y + ink_h, margin:width - margin] = 0
        boxes.append((margin, y, width - 2 * margin, ink_h))
        y += line_h + gap
    return Image.fromarray(arr), boxes


# ------------------------------------------------------------------ skew ----

@pytest.mark.parametrize('angle', [-3.0, -1.5, 0.0, 1.5, 3.0])
def test_estimate_skew_recovers_a_known_rotation(angle):
    img, _ = make_page(n_lines=7)
    tilted = seg.rotate(img, -angle)
    assert abs(seg.estimate_skew(seg.to_gray(tilted)) - angle) < 0.3


def test_estimate_skew_returns_zero_on_a_blank_page():
    blank = np.full((400, 600), 255, np.uint8)
    assert seg.estimate_skew(blank) == 0.0


def test_rotate_expands_canvas_so_nothing_is_clipped():
    img = Image.new('L', (400, 200), 255)
    out = seg.rotate(img, 10)
    assert out.size[0] > 400 and out.size[1] > 200


def test_residual_skew_detects_a_tilt_the_boxes_still_carry():
    img, _ = make_page(n_lines=6)
    tilted = seg.rotate(img, -2.0)
    mask = seg.binarize(seg.to_gray(tilted))
    # Deliberately skip deskewing, so the residual is the whole 2 degrees.
    boxes = seg.detect_lines(mask)
    assert abs(seg.residual_skew(mask, boxes) - 2.0) < 0.5


# -------------------------------------------------------------- detection ---

def test_detect_lines_finds_every_line_on_a_clean_page():
    img, truth = make_page(n_lines=8)
    layout = seg.segment_page(img, do_deskew=False, pad=0)
    assert len(layout.lines) == len(truth)
    for box, (x, y, w, h) in zip(layout.lines, truth):
        assert abs(box.y - y) <= 2 and abs(box.h - h) <= 2


def test_short_lines_are_kept_not_filtered_as_noise():
    """A two-word line carries little ink but is still text.

    An area-scaled noise floor drops it; the threshold has to be relative to
    the page's other lines instead.
    """
    img, _ = make_page(n_lines=5, width=1600)
    arr = np.vstack([np.array(img), np.full((150, 1600), 255, np.uint8)])
    arr[-100:-40, 60:200] = 0        # one very short final line, 140px wide
    layout = seg.segment_page(Image.fromarray(arr), do_deskew=False)
    assert len(layout.lines) == 6
    assert layout.lines[-1].w < 200   # the short one survived as its own line


def test_a_diacritic_strip_does_not_become_its_own_line():
    """Sinhala vowel signs sit in a strip above the body of the line."""
    arr = np.full((200, 800), 255, np.uint8)
    arr[60:120, 40:760] = 0          # body
    arr[38:52, 100:600] = 0          # detached strip 8px above it
    layout = seg.segment_page(Image.fromarray(arr), do_deskew=False)
    assert len(layout.lines) == 1
    assert layout.lines[0].h >= 70   # the merged box covers both


def make_written_page(n_lines=5, glyph_h=40, gap=60, connect=True):
    """A page of glyph-like blobs, optionally with strokes touching the line below.

    Solid bars are not a stand-in for handwriting here: a wide solid rectangle
    binarizes to its outline, so its row profile has a hollow middle that looks
    like a gap between lines. Rows of small blobs binarize the way real glyphs do.
    """
    height = 2 * gap + n_lines * glyph_h + (n_lines - 1) * gap
    arr = np.full((height, 900), 255, np.uint8)
    tops = [gap + i * (glyph_h + gap) for i in range(n_lines)]
    for y in tops:
        for x in range(60, 840, 35):
            arr[y:y + glyph_h, x:x + 20] = 0
    if connect:
        # Descenders that run into the line below -- what makes the components
        # chain on a real page.
        for y in tops[:-1]:
            for x in (200, 500, 760):
                arr[y + glyph_h:y + glyph_h + gap + 4, x:x + 4] = 0
    return Image.fromarray(arr), tops


def test_lines_touching_the_line_below_are_still_separated():
    """Real handwriting joins one line to the next, and the components then chain.

    On a phone scan of a notebook page this was the whole failure: 24 of 125
    components spanned more than one line, six lines came back as one box 879px
    tall, the routing check then read that as a single-line crop, and the app
    returned an empty string. `_split_tall_boxes` cuts such a block back apart.
    """
    img, tops = make_written_page(n_lines=5, connect=True)
    layout = seg.segment_page(img, do_deskew=False)
    assert len(layout.lines) == 5
    # Each box must cover its own line's glyphs. It may start higher than the
    # glyphs do -- the cut is made in the middle of the gap, so the descender
    # coming down from the line above rides along with the line it touches,
    # which is what a human would do with it too.
    for box, top in zip(layout.lines, tops):
        assert box.y <= top and box.y + box.h >= top + 40


def test_an_unconnected_page_is_unchanged_by_the_splitter():
    """The splitter must not touch a page the first pass already got right."""
    img, tops = make_written_page(n_lines=5, connect=False)
    layout = seg.segment_page(img, do_deskew=False)
    assert len(layout.lines) == 5


def test_a_single_thick_shape_is_not_cut_at_its_hollow_middle():
    """A solid block binarizes to two edges around a hollow centre. That is not
    two lines: the gap is wider than the runs, which is the guard the splitter
    uses to tell a block of text from one thick shape."""
    arr = np.full((400, 900), 255, np.uint8)
    arr[60:150, 50:850] = 0          # one thick bar
    arr[250:290, 50:850] = 0         # a thinner one below it
    layout = seg.segment_page(Image.fromarray(arr), do_deskew=False)
    assert len(layout.lines) == 2


def test_two_real_lines_of_unequal_height_stay_separate():
    """The counterpart risk: line boxes are cropped to their ink, so a line of
    short glyphs really is half the height of one with ascenders. Merging on
    thinness alone chained across a page and collapsed 8 lines into 2."""
    arr = np.full((400, 900), 255, np.uint8)
    arr[60:150, 50:850] = 0          # tall line
    arr[195:235, 50:850] = 0         # short line, a normal gap below
    layout = seg.segment_page(Image.fromarray(arr), do_deskew=False)
    assert len(layout.lines) == 2


def test_paragraph_breaks_are_flagged_on_the_larger_gap():
    arr = np.full((900, 800), 255, np.uint8)
    tops = [50, 130, 210, 380, 460, 540]      # a double gap before the fourth
    for y in tops:
        arr[y:y + 50, 40:760] = 0
    layout = seg.segment_page(Image.fromarray(arr), do_deskew=False)
    assert len(layout.lines) == 6
    assert [b.para_break for b in layout.lines] == [False, False, False,
                                                    True, False, False]


def test_blank_page_yields_no_lines():
    blank = Image.fromarray(np.full((500, 700), 255, np.uint8))
    assert seg.segment_page(blank).lines == []


# ---------------------------------------------------------------- splitting --

def test_split_to_fit_cuts_an_over_wide_line_into_fitting_pieces():
    """The recogniser refuses anything past MAX_WIDTH at 64px tall, returning
    '' rather than raising, so an unsplit long line is a silent total loss."""
    h = 60
    w = int(h * seg.MAX_ASPECT * 2.5)         # 2.5x over the limit
    arr = np.full((h, w), 255, np.uint8)
    for x in range(20, w - 20, 120):          # words with clear gaps between
        arr[15:45, x:x + 80] = 0

    crop = Image.fromarray(arr)
    pieces = seg.split_to_fit(crop, seg.binarize(seg.to_gray(crop)))

    assert len(pieces) >= 3
    for piece in pieces:
        assert piece.width / piece.height <= seg.MAX_ASPECT + 1e-6
        assert round(piece.width * (IMG_HEIGHT / piece.height)) <= MAX_WIDTH
    assert sum(p.width for p in pieces) == crop.width      # nothing dropped


def test_split_to_fit_leaves_a_line_that_already_fits_alone():
    crop = Image.new('L', (400, 60), 255)
    pieces = seg.split_to_fit(crop, seg.binarize(seg.to_gray(crop)))
    assert len(pieces) == 1 and pieces[0] is crop


def test_split_columns_prefer_word_gaps_over_the_exact_midpoint():
    mask = np.zeros((40, 400), np.uint8)
    mask[10:30, 0:150] = 255
    mask[10:30, 250:400] = 255        # a wide gap from 150 to 250
    cuts = seg.find_split_columns(mask, n_parts=2)
    assert len(cuts) == 1
    assert 150 < cuts[0] < 250        # inside the gap, not at column 200 by luck


def test_split_falls_back_to_a_hard_cut_when_there_is_no_gap():
    """Cutting mid-glyph costs a character or two; not cutting costs the line."""
    mask = np.full((40, 400), 255, np.uint8)
    cuts = seg.find_split_columns(mask, n_parts=2)
    assert cuts == [200]


# ----------------------------------------------------------------- routing --

def test_a_page_is_routed_to_the_page_path():
    img, _ = make_page(n_lines=8)
    layout = seg.segment_page(img)
    assert pg.looks_like_page(layout, img)


def test_a_single_line_crop_is_not_routed_to_the_page_path():
    """Routing a cropped line through segmentation measured 5 CER points worse
    than reading it directly, so this decision has to hold."""
    arr = np.full((90, 900), 255, np.uint8)
    arr[30:70, 20:880] = 0
    img = Image.fromarray(arr)
    assert not pg.looks_like_page(seg.segment_page(img), img)


def test_one_tall_line_beside_specks_is_not_a_page():
    """Noise specks drag the median line height down; without a consistency
    check this shape (bands of 21/21/26/201/25 px) routed to the page path."""
    arr = np.full((385, 2800), 255, np.uint8)
    arr[90:290, 40:2700] = 0          # the actual line
    for x in (100, 900, 1800):        # specks on their own rows
        arr[20:41, x:x + 60] = 0
        arr[330:351, x:x + 60] = 0
    img = Image.fromarray(arr)
    assert not pg.looks_like_page(seg.segment_page(img), img)


def test_crop_lines_returns_one_entry_per_detected_line():
    img, truth = make_page(n_lines=5)
    layout = seg.segment_page(img, do_deskew=False)
    per_line = seg.crop_lines(layout)
    assert len(per_line) == len(truth)
    for box, pieces in per_line:
        assert pieces and all(p.width > 0 for p in pieces)


def test_render_boxes_produces_an_image_of_the_page_size():
    img, _ = make_page(n_lines=4)
    layout = seg.segment_page(img, do_deskew=False)
    assert seg.render_boxes(layout).size == layout.image.size

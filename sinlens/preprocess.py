"""Image preprocessing for the SinLens CRNN.

This module is the single source of truth for how a line image becomes a model
input. The Flask app and the training notebooks both call `prepare_line`, so
train/serve skew is structurally impossible; previously the app carried its own
copy of this logic and the two could drift silently.

Geometry contract
-----------------
Every line is resized to IMG_HEIGHT preserving aspect ratio, then right-padded
with white to a fixed width. Images whose resized width exceeds the target are
*rejected*, never truncated.

Truncation is why the printed corpus could not be used for pretraining: 74% of
printed lines resize to more than 768px, and the old pipeline cut them at 768
while keeping the full transcription, teaching the model to hallucinate the
missing 60% of the line. `prepare_line` therefore returns None on overflow and
the caller is expected to count and skip.
"""

import numpy as np
from PIL import Image

IMG_HEIGHT = 64

# Horizontal downsampling of the CNN backbone: pool1 /2, pool2 /2, pool3 /1.
# pool3 is (2, 1) so that height is pooled but width is not, which quadruples
# the CTC timestep budget relative to the original (2, 2).
DOWNSAMPLE_FACTOR = 4

# 1024 is the smallest width at which enough printed lines fit without any
# truncation to supply the 30k pretraining subsample (~34k of 90k qualify),
# and it yields 256 CTC timesteps, comfortably above the 79-char longest label
# in that subsample and the 70-char longest handwritten label.
MAX_WIDTH = 1024

# Padding is white because these are dark-ink-on-light-paper scans; padding
# with black would read as ink and the CNN would see a solid bar.
PAD_VALUE = 1.0


def to_grayscale_array(img):
    """PIL image (any mode) -> float32 HxW array in [0, 1]."""
    return np.array(img.convert('L'), dtype=np.float32) / 255.0


def resize_to_height(img, height=IMG_HEIGHT):
    """Resize preserving aspect ratio. Returns a PIL image."""
    w, h = img.size
    if h == 0:
        raise ValueError('image has zero height')
    new_w = max(1, int(round(w * (height / h))))
    return img.resize((new_w, height), Image.BILINEAR)


def deslant(arr, max_shear=1.0, steps=17):
    """Remove writing slant by shearing to maximise vertical ink alignment.

    Classic HTR deslanting (Vinciarelli & Luettin 2001): shear the image over a
    range of angles and keep the one whose column-wise ink profile is most
    concentrated, i.e. where vertical strokes line up into tall thin columns.
    Handwriting slant varies per writer; normalising it removes a nuisance
    dimension the model would otherwise have to spend capacity on.

    `arr` is a float32 HxW array in [0, 1], ink dark. Returns the same shape.
    """
    import cv2

    ink = 1.0 - arr  # ink high, paper zero
    h, w = ink.shape
    best_score, best_shear = -1.0, 0.0

    for shear in np.linspace(-max_shear, max_shear, steps):
        m = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        warped = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        col = warped.sum(axis=0)
        # Sum of squares peaks when ink is concentrated in few columns.
        score = float((col ** 2).sum())
        if score > best_score:
            best_score, best_shear = score, float(shear)

    if abs(best_shear) < 1e-6:
        return arr
    m = np.float32([[1, best_shear, -best_shear * h / 2], [0, 1, 0]])
    out = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return np.clip(1.0 - out, 0.0, 1.0).astype(np.float32)


def pad_to_width(arr, max_width=MAX_WIDTH):
    """Right-pad with white to `max_width`. Returns None if the array is wider.

    Returning None rather than truncating is deliberate; see the module docstring.
    """
    h, w = arr.shape
    if w > max_width:
        return None
    if w == max_width:
        return arr
    pad = np.full((h, max_width - w), PAD_VALUE, dtype=np.float32)
    return np.concatenate([arr, pad], axis=1)


def timesteps_for(width, downsample=DOWNSAMPLE_FACTOR):
    """CTC timesteps the backbone emits for an input of `width` pixels."""
    return width // downsample


def min_timesteps_for_label(label):
    """Timesteps CTC needs to emit `label`: one per char, plus one per repeat.

    CTC must insert a blank between consecutive identical characters, so
    'll' needs three frames, not two.
    """
    if len(label) == 0:
        return 0
    repeats = sum(1 for i in range(1, len(label)) if label[i] == label[i - 1])
    return len(label) + repeats


def prepare_line(img, max_width=MAX_WIDTH, height=IMG_HEIGHT, apply_deslant=False):
    """Full path from a PIL image to a model-ready tensor.

    Returns (array of shape (height, max_width, 1), real_width) or
    (None, real_width) when the line is too wide to fit without truncation.
    `real_width` is the pre-padding width, used to derive the true CTC input
    length so the model is not credited for reading padding.
    """
    img = img.convert('L')
    img = resize_to_height(img, height)
    real_width = img.size[0]

    arr = np.array(img, dtype=np.float32) / 255.0
    if apply_deslant:
        arr = deslant(arr)

    padded = pad_to_width(arr, max_width)
    if padded is None:
        return None, real_width
    return padded[..., np.newaxis], real_width


def prepare_line_from_path(path, **kwargs):
    with Image.open(path) as img:
        return prepare_line(img, **kwargs)

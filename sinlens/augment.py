"""Handwriting-specific augmentation (CER plan item 2).

The original pipeline applied rotation +/-3 degrees, shear +/-0.15 at p=0.3, and
contrast jitter. Against 799 training lines that is far too weak, and the run it
produced overfit hard (train loss 4.36 vs val loss 42.69).

Everything here operates on a float32 HxWx1 array in [0, 1] with ink dark and
paper light, the same representation `sinlens.preprocess` produces, and returns
the same shape. Augmentation happens after padding, so the transforms must not
introduce dark artefacts in the white padding region; all of them are
`border_value=1.0` (white) or are applied before padding by the caller.

albumentations is optional: `build_augmenter` falls back to a numpy/OpenCV
implementation when it is unavailable, so a Colab runtime without it still
trains rather than crashing.
"""

import numpy as np

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
    ALBUMENTATIONS_VERSION = A.__version__
except ImportError:  # pragma: no cover - environment dependent
    A = None
    HAS_ALBUMENTATIONS = False
    ALBUMENTATIONS_VERSION = None


def _to_uint8(arr):
    return (np.clip(arr[..., 0], 0.0, 1.0) * 255).astype(np.uint8)


def _to_float(img):
    return (img.astype(np.float32) / 255.0)[..., np.newaxis]


def random_shear(arr, max_degrees=15.0, rng=None):
    """Random slant, the dominant per-writer nuisance dimension in handwriting.

    The CER plan calls for -15..+15 degrees; the original +/-0.15 shear factor is
    only about +/-8.5 degrees, roughly half the intended range.
    """
    import cv2
    rng = rng or np.random.default_rng()
    degrees = rng.uniform(-max_degrees, max_degrees)
    shear = np.tan(np.deg2rad(degrees))
    h, w = arr.shape[:2]
    m = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
    out = cv2.warpAffine(arr[..., 0], m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    return out[..., np.newaxis]


def random_stroke_width(arr, rng=None):
    """Thicken or thin strokes, mimicking pen/pressure variation.

    Erode and dilate are defined on bright regions, so the array is inverted to
    put ink high; dilating ink is what thickens a stroke.
    """
    import cv2
    rng = rng or np.random.default_rng()
    k = int(rng.integers(2, 4))
    kernel = np.ones((k, k), np.uint8)
    ink = 1.0 - arr[..., 0]
    ink = cv2.dilate(ink, kernel) if rng.random() < 0.5 else cv2.erode(ink, kernel)
    return (1.0 - ink)[..., np.newaxis]


def build_augmenter(strength='medium', seed=None):
    """Return a callable f(arr) -> arr. Uses albumentations when available."""
    rng = np.random.default_rng(seed)

    if not HAS_ALBUMENTATIONS:
        return _numpy_augmenter(strength, rng)

    scale = {'light': 0.5, 'medium': 1.0, 'strong': 1.5}[strength]

    # albumentations renamed several arguments between 1.x and 2.x, so the
    # pipeline is constructed defensively and the version is pinned in
    # requirements.txt. A silent argument change here degrades CER without error.
    transforms = [
        A.ElasticTransform(alpha=30 * scale, sigma=6, p=0.3),
        A.GridDistortion(num_steps=5, distort_limit=0.15 * scale, p=0.3),
        A.Rotate(limit=3 * scale, border_mode=0, fill=255, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2 * scale,
                                   contrast_limit=0.3 * scale, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(p=0.2),
    ]
    pipeline = A.Compose(transforms)

    def augment(arr):
        img = _to_uint8(arr)
        img = pipeline(image=img)['image']
        out = _to_float(img)
        if rng.random() < 0.6:
            out = random_shear(out, 15.0 * scale, rng)
        if rng.random() < 0.4:
            out = random_stroke_width(out, rng)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    return augment


def _numpy_augmenter(strength, rng):
    """Fallback with no albumentations dependency: shear, stroke, contrast, blur."""
    import cv2
    scale = {'light': 0.5, 'medium': 1.0, 'strong': 1.5}[strength]

    def augment(arr):
        out = arr
        if rng.random() < 0.6:
            out = random_shear(out, 15.0 * scale, rng)
        if rng.random() < 0.4:
            out = random_stroke_width(out, rng)
        if rng.random() < 0.5:
            factor = rng.uniform(1 - 0.3 * scale, 1 + 0.3 * scale)
            out = np.clip(0.5 + (out - 0.5) * factor, 0.0, 1.0)
        if rng.random() < 0.2:
            out = cv2.GaussianBlur(out[..., 0], (3, 3), 0)[..., np.newaxis]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    return augment


def preview(samples, augmenter, out_path, n=20):
    """Write a contact sheet of augmented samples for visual inspection.

    Over-strong distortion is a silent CER regression: the loss still falls, the
    transcriptions get worse. Looking at the images is the only reliable check.
    """
    from PIL import Image

    rows = []
    for arr in samples[:n]:
        rows.append(_to_uint8(augmenter(arr.copy())))
    if not rows:
        raise ValueError('no samples to preview')
    sheet = np.concatenate(rows, axis=0)
    Image.fromarray(sheet).save(out_path)
    return out_path

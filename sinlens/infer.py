"""Serving-side handwritten recognition for the current (post-refactor) model.

Uses exactly the same `sinlens.preprocess.prepare_line` the training pipeline
uses. That identity is the point of the module: the previous app carried its
own copy of the resize/pad code, so any change to training preprocessing would
have degraded serving silently rather than failing loudly.
"""

import os

import numpy as np

from . import charset as cs
from .decode import ctc_decode_greedy
from .model import build_crnn
from .preprocess import MAX_WIDTH, prepare_line, timesteps_for

WEIGHTS_NAME = 'sinlens_crnn.weights.h5'


def softmax(logits):
    logits = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=-1, keepdims=True)


class Recognizer:
    """Single-line handwritten recognition, current architecture."""

    format = 'current'

    def __init__(self, weights_path, charset=None, max_width=MAX_WIDTH, apply_deslant=False):
        self.charset = charset or cs.load()
        self.max_width = max_width
        self.apply_deslant = apply_deslant
        self.model = build_crnn(self.charset.num_classes, width=None)
        self.model.load_weights(weights_path)

    def recognize(self, pil_img):
        text, = self.recognize_batch([pil_img])
        return text

    def recognize_batch(self, pil_images):
        """Returns one string per image. Over-wide lines return '' rather than
        a truncated guess -- a wrong transcription of 40% of a line is worse
        than an explicit failure, and the caller can segment and retry."""
        prepared, widths, index = [], [], []
        for i, img in enumerate(pil_images):
            arr, real_w = prepare_line(img, max_width=self.max_width,
                                       apply_deslant=self.apply_deslant)
            if arr is None:
                continue
            prepared.append(arr)
            widths.append(timesteps_for(real_w))
            index.append(i)

        results = [''] * len(pil_images)
        if not prepared:
            return results

        logits = self.model.predict(np.stack(prepared), verbose=0)
        texts = ctc_decode_greedy(softmax(logits), self.charset, input_lengths=widths)
        for i, text in zip(index, texts):
            results[i] = text.strip()
        return results


def load_from_dir(checkpoint_dir, **kwargs):
    """Load the current-format recognizer, or return None if absent."""
    weights = os.path.join(checkpoint_dir, WEIGHTS_NAME)
    if not os.path.exists(weights):
        return None
    return Recognizer(weights, **kwargs)


def load_best_available(checkpoint_dir, **kwargs):
    """Prefer the current-format checkpoint; fall back to the legacy one.

    Lets the app keep serving on the old checkpoint until Phase 2 produces a
    replacement, without either model's code being duplicated in app.py.
    """
    recognizer = load_from_dir(checkpoint_dir, **kwargs)
    if recognizer is not None:
        return recognizer

    from . import legacy
    return legacy.load_from_dir(checkpoint_dir)

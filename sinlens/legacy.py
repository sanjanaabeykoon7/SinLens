# safe to delete this file
"""The pre-refactor CRNN, frozen for compatibility. Do not build on this.

`sinlens.model` deliberately departs from this architecture in four ways
(pool3 stride, dynamic width, logits instead of softmax, blank at index 0), so
the old `sinlens_crnn_best.weights.h5` cannot load into it. This module keeps
the old definition alive so that:

* the Flask app keeps serving while Phase 2 trains a replacement, and
* `scripts/eval_legacy_checkpoint.py` can reproduce the published 56.94%.

It exists to be deleted once a checkpoint from the new pipeline ships.
"""

import json
import os

import numpy as np
from PIL import Image

L_IMG_HEIGHT = 64
L_MAX_WIDTH = 768
L_DOWNSAMPLE_FACTOR = 8


def build_legacy_crnn(num_classes, height=L_IMG_HEIGHT, width=L_MAX_WIDTH):
    """Softmax head, blank at the last index, pool3 (2, 2) -> 96 timesteps."""
    import keras
    from keras import layers

    inp = keras.Input(shape=(height, width, 1), name='backbone_input')
    x = inp
    for block, (chans, n_convs) in enumerate([(32, 2), (64, 2), (128, 1)], start=1):
        for suffix in 'ab'[:n_convs]:
            x = layers.Conv2D(chans, 3, padding='same', name=f'backbone_conv{block}{suffix}')(x)
            x = layers.BatchNormalization(name=f'backbone_bn{block}{suffix}')(x)
            x = layers.Activation('relu')(x)
        x = layers.MaxPool2D((2, 2), name=f'backbone_pool{block}')(x)

    x = layers.Permute((2, 1, 3), name='swap_h_w')(x)
    x = layers.Reshape((x.shape[1], x.shape[2] * 128), name='reshape_to_seq')(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True), name='bilstm_1')(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True), name='bilstm_2')(x)
    out = layers.Dense(num_classes, activation='softmax', name='ctc_out')(x)
    return keras.Model(inp, out, name='sinlens_crnn_legacy')


def legacy_preprocess(pil_img):
    """The old pipeline, truncation included. Returns (array, real_width).

    Kept bug-for-bug so the legacy checkpoint sees exactly what it was trained
    on. Note this DOES truncate past 768px; that is the behaviour being retired,
    not a pattern to copy. See sinlens.preprocess for the replacement.
    """
    img = pil_img.convert('L')
    w, h = img.size
    new_w = max(1, int(w * (L_IMG_HEIGHT / h)))
    img = img.resize((new_w, L_IMG_HEIGHT))
    arr = np.array(img, dtype=np.float32) / 255.0

    if new_w >= L_MAX_WIDTH:
        arr = arr[:, :L_MAX_WIDTH]
    else:
        pad = np.ones((L_IMG_HEIGHT, L_MAX_WIDTH - new_w), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)
    return arr[..., np.newaxis], new_w


def legacy_decode(probs, idx_to_char, blank_idx):
    """Greedy CTC decode with blank at the LAST index, not 0."""
    ids = np.argmax(probs, axis=-1)
    out = []
    for seq in ids:
        chars, prev = [], -1
        for idx in seq:
            idx = int(idx)
            if idx != prev and idx != blank_idx:
                chars.append(idx_to_char.get(idx, ''))
            prev = idx
        out.append(''.join(chars))
    return out


class LegacyRecognizer:
    """Single-line handwritten recognition using the pre-refactor checkpoint."""

    format = 'legacy'

    def __init__(self, weights_path, vocab_path):
        with open(vocab_path, encoding='utf-8') as f:
            vocab = json.load(f)
        self.idx_to_char = {int(k): v for k, v in vocab['idx_to_char'].items()}
        self.num_classes = len(self.idx_to_char) + 1
        self.blank_idx = self.num_classes - 1
        self.model = build_legacy_crnn(self.num_classes)
        self.model.load_weights(weights_path)

    def recognize(self, pil_img):
        arr, _ = legacy_preprocess(pil_img)
        probs = self.model.predict(arr[np.newaxis, ...], verbose=0)
        return legacy_decode(probs, self.idx_to_char, self.blank_idx)[0].strip()

    def recognize_batch(self, pil_images):
        arrs = np.stack([legacy_preprocess(im)[0] for im in pil_images])
        probs = self.model.predict(arrs, verbose=0)
        return [t.strip() for t in legacy_decode(probs, self.idx_to_char, self.blank_idx)]


def load_from_dir(checkpoint_dir):
    """Load the legacy recognizer from a checkpoint directory, or return None."""
    weights = os.path.join(checkpoint_dir, 'sinlens_crnn_best.weights.h5')
    vocab = os.path.join(checkpoint_dir, 'sinlens_crnn_vocab.json')
    if not (os.path.exists(weights) and os.path.exists(vocab)):
        return None
    return LegacyRecognizer(weights, vocab)


def open_image(path):
    with Image.open(path) as im:
        return im.copy()

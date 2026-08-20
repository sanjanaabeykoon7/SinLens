"""Re-evaluate the existing (pre-refactor) handwritten checkpoint.

Purpose is twofold:

1. **Validate the new code against a known number.** If `sinlens.decode.cer`
   and the legacy architecture together reproduce the published 56.94%, the new
   decoding and metric code is correct. A mismatch means a bug in the refactor,
   not a change in the model.

2. **Show what the published number actually measures.** The legacy run
   checkpointed on this same 227-image test set and then reported on it, so
   56.94% is test-selected. It is reproduced here for continuity, not adopted
   as the baseline.

The legacy checkpoint cannot yield an honest baseline by re-evaluation alone:
it was trained on all 908 images, which includes the 109 now held out as val,
so its val CER would be a training-set score. An honest baseline requires
retraining under the new protocol (Phase 1).

Legacy architecture (softmax head, blank at the last index, pool3 (2,2),
MAX_WIDTH 768) is reproduced verbatim here rather than imported from
sinlens.model, which has deliberately moved on from all four of those choices.
"""

import csv
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sinlens.decode import cer, levenshtein  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), '..')
CKPT_DIR = os.path.join(REPO, 'output/checkpoints/handwritten')
WEIGHTS = os.path.join(CKPT_DIR, 'sinlens_crnn_best.weights.h5')
VOCAB = os.path.join(CKPT_DIR, 'sinlens_crnn_vocab.json')

L_HEIGHT, L_MAX_WIDTH = 64, 768


def build_legacy_model(num_classes):
    import keras
    from keras import layers

    inp = keras.Input(shape=(L_HEIGHT, L_MAX_WIDTH, 1), name='backbone_input')
    x = inp
    for block, (chans, convs) in enumerate([(32, 2), (64, 2), (128, 1)], start=1):
        for j, suffix in zip(range(convs), 'ab'):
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


def legacy_preprocess(path):
    """Verbatim reproduction of the old pipeline, truncation included."""
    with Image.open(path) as im:
        img = im.convert('L')
        w, h = img.size
        new_w = max(1, int(w * (L_HEIGHT / h)))
        img = img.resize((new_w, L_HEIGHT))
        arr = np.array(img, dtype=np.float32) / 255.0
    if new_w >= L_MAX_WIDTH:
        arr = arr[:, :L_MAX_WIDTH]
    else:
        pad = np.ones((L_HEIGHT, L_MAX_WIDTH - new_w), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)
    return arr[..., np.newaxis], new_w


def legacy_decode(probs, idx_to_char, blank_idx):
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


def evaluate(model, idx_to_char, blank_idx, rows, images_dir, batch=16):
    preds, refs, truncated = [], [], 0
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        arrs = []
        for name, _ in chunk:
            arr, real_w = legacy_preprocess(os.path.join(images_dir, name + '.png'))
            if real_w >= L_MAX_WIDTH:
                truncated += 1
            arrs.append(arr)
        probs = model.predict(np.stack(arrs), verbose=0)
        preds.extend(legacy_decode(probs, idx_to_char, blank_idx))
        refs.extend(t for _, t in chunk)
    return preds, refs, truncated


def main():
    for path in (WEIGHTS, VOCAB):
        if not os.path.exists(path):
            sys.exit(f'missing {path}')

    with open(VOCAB, encoding='utf-8') as f:
        vocab = json.load(f)
    idx_to_char = {int(k): v for k, v in vocab['idx_to_char'].items()}
    num_classes = len(idx_to_char) + 1
    blank_idx = num_classes - 1
    print(f'legacy vocab: {len(idx_to_char)} chars, {num_classes} classes, blank at {blank_idx}')

    model = build_legacy_model(num_classes)
    model.load_weights(WEIGHTS)

    with open(os.path.join(REPO, 'data/test/hw_labels.csv'), encoding='utf-8') as f:
        rows = [(r['file_name'], str(r['text'])) for r in csv.DictReader(f)]

    preds, refs, truncated = evaluate(model, idx_to_char, blank_idx,
                                      rows, os.path.join(REPO, 'data/test/handwritten'))

    score = cer(preds, refs)
    print(f'\nheld-out images evaluated: {len(refs)}  (truncated by legacy 768px cap: {truncated})')
    print(f'corpus CER: {score * 100:.2f}%   [published: 56.94%]')
    print(f'total edits: {sum(levenshtein(p, r) for p, r in zip(preds, refs))} '
          f'/ {sum(len(r) for r in refs)} reference chars')
    print('\nNOTE: the legacy run selected its checkpoint on these same 227 images,')
    print('      so this figure is test-selected and is not an honest baseline.')

    print('\nfirst 5 predictions:')
    for p, r in list(zip(preds, refs))[:5]:
        print(f'  ref : {r}\n  pred: {p}\n')


if __name__ == '__main__':
    main()

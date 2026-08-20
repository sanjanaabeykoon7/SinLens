"""tf.data pipelines for CTC training. Replaces notebook cells 8 and 10.

Two guarantees this module makes that the original pipeline did not:

* **Nothing is truncated.** Samples wider than MAX_WIDTH are rejected and
  counted. The old feasibility check compared label length against the fixed
  96-timestep budget, which a 53-character printed label passes even when 60%
  of its image was cut away, so truncated samples trained silently.

* **Rejections are reported.** `build_index` returns a RejectionReport so a run
  can print exactly how many samples were dropped and why, instead of the old
  `continue` inside a generator that discarded samples invisibly.
"""

import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf

from .charset import BLANK_IDX
from .preprocess import (
    IMG_HEIGHT, MAX_WIDTH, DOWNSAMPLE_FACTOR,
    min_timesteps_for_label, prepare_line_from_path, timesteps_for,
)


@dataclass
class RejectionReport:
    total: int = 0
    kept: int = 0
    missing_file: int = 0
    out_of_charset: int = 0
    too_wide: int = 0
    too_few_timesteps: int = 0
    examples: dict = field(default_factory=dict)

    def summary(self):
        lines = [f'kept {self.kept}/{self.total} ({self.kept / max(self.total, 1) * 100:.1f}%)']
        for label, n in (('missing file', self.missing_file),
                         ('out of charset', self.out_of_charset),
                         ('too wide (would truncate)', self.too_wide),
                         ('too few timesteps for label', self.too_few_timesteps)):
            if n:
                pct = n / max(self.total, 1) * 100
                ex = self.examples.get(label)
                suffix = f'  e.g. {ex}' if ex else ''
                lines.append(f'  rejected {n:6d} ({pct:5.1f}%) - {label}{suffix}')
        return '\n'.join(lines)


def read_labels(csv_path):
    """Read a `file_name,text` CSV into a list of (file_name, text)."""
    with open(csv_path, encoding='utf-8') as f:
        return [(r['file_name'], str(r['text'])) for r in csv.DictReader(f)]


def load_split(split_path):
    """Load a frozen split json -> dict of file_name -> 'train' | 'val'."""
    with open(split_path, encoding='utf-8') as f:
        return json.load(f)['split']


def build_index(rows, images_dir, charset, max_width=MAX_WIDTH,
                downsample=DOWNSAMPLE_FACTOR, ext='.png', probe_images=True):
    """Filter rows to those that can be trained on honestly.

    Returns (samples, report) where each sample is
    (path, encoded_label, real_width). Set `probe_images=False` to skip the
    per-file size probe when widths are already known to fit (it opens every
    image, which is slow on 90k files but is the only way to be certain).
    """
    from PIL import Image

    report = RejectionReport(total=len(rows))
    samples = []

    for name, text in rows:
        path = os.path.join(images_dir, name + ext)
        if not os.path.exists(path):
            report.missing_file += 1
            continue

        if not charset.covers(text):
            report.out_of_charset += 1
            report.examples.setdefault('out of charset', repr(''.join(sorted(charset.missing(text)))))
            continue

        label = charset.encode(text)

        if probe_images:
            with Image.open(path) as im:
                w, h = im.size
            real_width = max(1, int(round(w * (IMG_HEIGHT / h))))
        else:
            real_width = max_width

        if real_width > max_width:
            report.too_wide += 1
            continue

        if timesteps_for(real_width, downsample) < min_timesteps_for_label(label):
            report.too_few_timesteps += 1
            continue

        samples.append((path, label, real_width))
        report.kept += 1

    return samples, report


def make_dataset(samples, charset, batch_size=16, max_width=MAX_WIDTH,
                 max_label_len=None, shuffle=True, augment_fn=None,
                 apply_deslant=False, seed=None):
    """Build a batched tf.data pipeline yielding the four CTC inputs.

    Yields (image, padded_label, input_length, label_length).

    Labels are padded with BLANK_IDX purely as filler; `label_length` is what
    `keras.ops.ctc_loss` actually reads, so the padding is never scored.
    """
    if not samples:
        raise ValueError('no samples; check build_index rejections')
    if max_label_len is None:
        max_label_len = max(len(lbl) for _, lbl, _ in samples)

    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    widths = [s[2] for s in samples]
    rng = np.random.default_rng(seed)

    def gen():
        order = np.arange(len(paths))
        if shuffle:
            rng.shuffle(order)
        for i in order:
            arr, real_w = prepare_line_from_path(
                paths[i], max_width=max_width, apply_deslant=apply_deslant)
            if arr is None:
                # build_index already excluded these; reaching here means the
                # index and the images disagree, which must not pass silently.
                raise RuntimeError(
                    f'{paths[i]} resized to {real_w}px > max_width {max_width}; '
                    're-run build_index against these images')
            if augment_fn is not None:
                arr = augment_fn(arr)

            label = labels[i]
            padded = label + [BLANK_IDX] * (max_label_len - len(label))
            yield (arr.astype(np.float32),
                   np.array(padded, dtype=np.int32),
                   np.int32(timesteps_for(real_w)),
                   np.int32(len(label)))

    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(IMG_HEIGHT, max_width, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(max_label_len,), dtype=tf.int32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ))
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def decode_targets(padded_labels, label_lengths, charset):
    """Recover ground-truth strings from a padded label batch.

    Slices by `label_length` rather than filtering out BLANK_IDX. Filtering
    would be wrong the moment a real character is ever assigned index 0, and it
    silently couples the ground truth to the padding convention.
    """
    out = []
    for row, n in zip(np.asarray(padded_labels), np.asarray(label_lengths)):
        out.append(charset.decode(row[:int(n)]))
    return out

"""Frozen character set shared by every SinLens CRNN stage.

The charset is deliberately *frozen* on disk (`sinlens/charset.json`). Printed
pretraining and handwritten fine-tuning must agree on the width and the ordering
of the `ctc_out` layer, otherwise the pretrained head cannot be transferred.
Regenerating the file invalidates every existing checkpoint.

Blank is index 0, matching the `mask_index=0` default of `keras.ops.ctc_loss`
and `keras.ops.ctc_decode`, and pyctcdecode's convention. Real characters
occupy 1..N.
"""

import json
import os

CHARSET_PATH = os.path.join(os.path.dirname(__file__), 'charset.json')

BLANK_IDX = 0


class Charset:
    """Bidirectional char <-> index mapping with blank reserved at 0."""

    def __init__(self, chars):
        if len(set(chars)) != len(chars):
            raise ValueError('charset contains duplicate characters')
        self.chars = list(chars)
        self.char_to_idx = {c: i + 1 for i, c in enumerate(self.chars)}
        self.idx_to_char = {i + 1: c for i, c in enumerate(self.chars)}
        self.blank_idx = BLANK_IDX

    @property
    def num_classes(self):
        """Size of the softmax / ctc_out layer, blank included."""
        return len(self.chars) + 1

    def encode(self, text):
        """Text -> list of indices. Raises on out-of-charset input."""
        try:
            return [self.char_to_idx[c] for c in text]
        except KeyError as e:
            raise KeyError(f'character {e.args[0]!r} is not in the frozen charset') from None

    def decode(self, indices):
        """Indices -> text. Blank and unknown indices are dropped."""
        return ''.join(self.idx_to_char.get(int(i), '') for i in indices)

    def covers(self, text):
        """True if every character of `text` is in the charset."""
        return all(c in self.char_to_idx for c in text)

    def missing(self, text):
        """The set of characters in `text` that the charset does not cover."""
        return {c for c in text if c not in self.char_to_idx}

    def __len__(self):
        return len(self.chars)

    def __repr__(self):
        return f'<Charset {len(self.chars)} chars + blank = {self.num_classes} classes>'


def load(path=CHARSET_PATH):
    """Load the frozen charset from disk."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if data.get('blank_index') != BLANK_IDX:
        raise ValueError(f'charset.json declares blank_index={data.get("blank_index")}, expected {BLANK_IDX}')
    return Charset(data['chars'])


def save(charset, path=CHARSET_PATH, note=''):
    """Write a charset to disk. Used once, by scripts/build_charset.py."""
    payload = {
        'version': 1,
        'blank_index': BLANK_IDX,
        'num_classes': charset.num_classes,
        'note': note,
        'chars': charset.chars,
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

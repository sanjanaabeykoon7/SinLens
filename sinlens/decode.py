"""CTC decoding and the CER metric.

Greedy decoding is what the current system uses. Beam search with a Sinhala
KenLM (CER-plan item 4) plugs in here as `ctc_decode_beam` without retraining,
because it consumes the same softmax array.
"""

import numpy as np

from .charset import BLANK_IDX


def ctc_decode_greedy(probs, charset, input_lengths=None):
    """Best-path decode. `probs` is (batch, time, classes); returns list of str.

    `input_lengths` is the true (unpadded) timestep count per sample. Without
    it, decoding reads the frames produced from white padding, where the model
    is unconstrained and often emits spurious characters that inflate CER.
    """
    ids = np.argmax(probs, axis=-1)
    out = []
    for i, seq in enumerate(ids):
        limit = len(seq) if input_lengths is None else min(int(input_lengths[i]), len(seq))
        chars, prev = [], -1
        for idx in seq[:limit]:
            idx = int(idx)
            if idx != prev and idx != BLANK_IDX:
                chars.append(charset.idx_to_char.get(idx, ''))
            prev = idx
        out.append(''.join(chars))
    return out


def build_beam_decoder(charset, kenlm_path=None, alpha=0.5, beta=1.5):
    """Build a pyctcdecode beam decoder, optionally shallow-fused with a KenLM.

    CER-plan item 4: no retraining, this consumes the same softmax array greedy
    decoding does. Blank must be index 0 for pyctcdecode's label ordering, which
    is why `sinlens.charset` reserves it there.

    `alpha` (LM weight) and `beta` (length bonus) must be tuned on the
    **validation** split. Tuning them against test would reintroduce the
    selection flaw that made the 56.94% figure unreliable.
    """
    from pyctcdecode import build_ctcdecoder

    # pyctcdecode takes labels positionally with the blank first.
    labels = [''] + list(charset.chars)
    return build_ctcdecoder(labels, kenlm_model_path=kenlm_path, alpha=alpha, beta=beta)


def ctc_decode_beam(probs, decoder, input_lengths=None, beam_width=100):
    """Beam-search decode a (batch, time, classes) softmax array."""
    out = []
    for i, mat in enumerate(np.asarray(probs)):
        limit = len(mat) if input_lengths is None else min(int(input_lengths[i]), len(mat))
        logits = np.log(np.clip(mat[:limit], 1e-12, None))
        out.append(decoder.decode(logits, beam_width=beam_width))
    return out


def levenshtein(a, b):
    """Edit distance, O(min(len)) memory."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def cer(predictions, references):
    """Corpus-level CER: total edit distance / total reference characters.

    Corpus-level, not the mean of per-line rates. Averaging per-line CER
    over-weights short lines, and the handwritten set has labels as short as 3
    characters where a single error is 33%.
    """
    if len(predictions) != len(references):
        raise ValueError(f'{len(predictions)} predictions vs {len(references)} references')
    errors = sum(levenshtein(p, r) for p, r in zip(predictions, references))
    total = sum(len(r) for r in references)
    if total == 0:
        raise ValueError('references contain no characters')
    return errors / total


def wer(predictions, references):
    """Corpus-level word error rate, whitespace-tokenised."""
    errors = sum(levenshtein(p.split(), r.split()) for p, r in zip(predictions, references))
    total = sum(len(r.split()) for r in references)
    if total == 0:
        raise ValueError('references contain no words')
    return errors / total

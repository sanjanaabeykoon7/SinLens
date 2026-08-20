"""Unit tests for the sinlens module. Run: python -m pytest tests/ -q

These guard the invariants that, when they broke silently, produced the 56.94%
result: truncation reachable from the training path, blank-index confusion, and
train/serve preprocessing drift.
"""

import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import charset as cs                     # noqa: E402
from sinlens import decode, preprocess                # noqa: E402
from sinlens.dataio import build_index, decode_targets  # noqa: E402


@pytest.fixture(scope='module')
def cset():
    return cs.load()


# --------------------------------------------------------------- charset ---

def test_blank_is_zero_and_unused_by_real_chars(cset):
    assert cset.blank_idx == 0
    assert 0 not in cset.char_to_idx.values()
    assert cset.num_classes == len(cset) + 1


def test_charset_roundtrips_every_label_in_both_corpora(cset):
    """Every label must either encode cleanly or be explicitly accounted for."""
    import csv
    repo = os.path.join(os.path.dirname(__file__), '..')
    for rel, min_coverage in (('data/train/hw_labels.csv', 1.0),
                              ('data/test/hw_labels.csv', 1.0),
                              ('data/train/printed_labels.csv', 0.99),
                              ('data/test/printed_labels.csv', 0.99)):
        path = os.path.join(repo, rel)
        if not os.path.exists(path):
            pytest.skip(f'{rel} not present')
        with open(path, encoding='utf-8') as f:
            texts = [str(r['text']) for r in csv.DictReader(f)]
        covered = [t for t in texts if cset.covers(t)]
        assert len(covered) / len(texts) >= min_coverage, rel
        for t in covered[:500]:
            assert cset.decode(cset.encode(t)) == t


def test_encode_rejects_unknown_character(cset):
    with pytest.raises(KeyError):
        cset.encode('definitely not in charset')


# ------------------------------------------------------------ preprocess ---

def test_pad_to_width_rejects_rather_than_truncates():
    """The single most important invariant: overflow must never silently cut."""
    wide = np.zeros((64, preprocess.MAX_WIDTH + 1), dtype=np.float32)
    assert preprocess.pad_to_width(wide) is None

    exact = np.zeros((64, preprocess.MAX_WIDTH), dtype=np.float32)
    assert preprocess.pad_to_width(exact).shape == (64, preprocess.MAX_WIDTH)


def test_prepare_line_returns_none_for_overwide_image(tmp_path):
    # 64px tall and far wider than MAX_WIDTH, so no resizing can save it.
    img = Image.new('L', (preprocess.MAX_WIDTH * 2, 64), color=255)
    arr, real_w = preprocess.prepare_line(img)
    assert arr is None
    assert real_w == preprocess.MAX_WIDTH * 2


def test_prepare_line_preserves_aspect_and_pads_white():
    img = Image.new('L', (200, 100), color=0)  # all ink
    arr, real_w = preprocess.prepare_line(img)
    assert real_w == 128                                   # 200 * (64/100)
    assert arr.shape == (64, preprocess.MAX_WIDTH, 1)
    assert arr[:, :real_w].max() == 0.0                    # content stayed dark
    assert arr[:, real_w:].min() == preprocess.PAD_VALUE   # padding is white


def test_min_timesteps_accounts_for_repeats():
    assert preprocess.min_timesteps_for_label([1, 2, 3]) == 3
    assert preprocess.min_timesteps_for_label([1, 1]) == 3      # blank between
    assert preprocess.min_timesteps_for_label([1, 1, 1]) == 5
    assert preprocess.min_timesteps_for_label([]) == 0


def test_deslant_leaves_upright_text_alone_and_is_shape_preserving():
    arr = np.ones((64, 200), dtype=np.float32)
    arr[10:54, 40:44] = 0.0     # a single upright vertical stroke
    arr[10:54, 120:124] = 0.0
    out = preprocess.deslant(arr)
    assert out.shape == arr.shape
    # Upright input is already maximally column-concentrated, so ink mass holds.
    assert abs((1 - out).sum() - (1 - arr).sum()) / (1 - arr).sum() < 0.05


# ----------------------------------------------------------------- model ---

def test_timestep_count_matches_downsample_factor():
    from sinlens.model import build_crnn, timestep_count
    for width in (256, 512, 1024):
        assert timestep_count(width) == width // 4
        model = build_crnn(num_classes=128, width=width)
        assert model.output_shape[1] == width // 4, width
        assert model.output_shape[2] == 128


def test_model_width_is_dynamic():
    from sinlens.model import build_crnn
    model = build_crnn(num_classes=128, width=None)
    assert model.output_shape[1] is None
    for width in (256, 1024):
        out = model.predict(np.zeros((1, 64, width, 1), dtype=np.float32), verbose=0)
        assert out.shape == (1, width // 4, 128)


def test_ctc_head_emits_logits_not_probabilities():
    """keras.ops.ctc_loss expects logits; a softmax head trains a wrong objective."""
    from sinlens.model import build_crnn
    model = build_crnn(num_classes=128, width=256)
    out = model.predict(np.random.rand(2, 64, 256, 1).astype(np.float32), verbose=0)
    sums = out.sum(axis=-1)
    assert not np.allclose(sums, 1.0, atol=1e-3), 'ctc_out looks like a softmax'


def test_full_crnn_checkpoint_transfers_sequence_layers(tmp_path, cset):
    """The stage-1 -> stage-2 path: BiLSTM and CTC head must come across."""
    import numpy as np
    from sinlens.model import build_crnn, load_transferable_weights

    source = build_crnn(cset.num_classes, width=None)
    path = str(tmp_path / 'full.weights.h5')
    source.save_weights(path)

    target = build_crnn(cset.num_classes, width=None)
    loaded, _ = load_transferable_weights(target, path, verbose=False)

    for critical in ('bilstm_1', 'bilstm_2', 'ctc_out'):
        assert critical in loaded
        assert np.allclose(source.get_layer(critical).get_weights()[0],
                           target.get_layer(critical).get_weights()[0])


def test_backbone_only_checkpoint_loads_into_full_crnn(tmp_path, cset):
    """Keras 3 matches weights structurally, so a conv-only file needs a
    conv-only model to load into. Loading it straight into the CRNN raises
    "Layer 'lstm_cell' expected 3 variables, but received 0"."""
    import numpy as np
    from sinlens.model import build_backbone_only, build_crnn, load_transferable_weights

    backbone = build_backbone_only()
    path = str(tmp_path / 'backbone.weights.h5')
    backbone.save_weights(path)

    model = build_crnn(cset.num_classes, width=None)
    lstm_before = model.get_layer('bilstm_1').get_weights()[0].copy()
    loaded, _ = load_transferable_weights(model, path, verbose=False)

    assert 'backbone_conv1a' in loaded
    assert 'bilstm_1' not in loaded and 'ctc_out' not in loaded
    assert np.allclose(backbone.get_layer('backbone_conv1a').get_weights()[0],
                       model.get_layer('backbone_conv1a').get_weights()[0])
    # The head must be left at its fresh init, not zeroed or corrupted.
    assert np.allclose(lstm_before, model.get_layer('bilstm_1').get_weights()[0])


def test_class_count_mismatch_skips_ctc_out_instead_of_loading_it(tmp_path, cset):
    """A checkpoint from a different charset must not quietly half-load.

    Keras 3 does NOT raise here — it skips the mismatched head and warns, which
    would leave a model that looks transferred but has a randomly-initialised
    CTC head. The shape check is what turns that into a reported skip, and the
    notebooks assert on `ctc_out` being in `loaded`.
    """
    from sinlens.model import build_crnn, load_transferable_weights

    path = str(tmp_path / 'other_charset.weights.h5')
    build_crnn(num_classes=7, width=None).save_weights(path)

    model = build_crnn(cset.num_classes, width=None)
    loaded, _ = load_transferable_weights(model, path, verbose=False)

    assert 'ctc_out' not in loaded, 'a 7-class head must not load into 128 classes'
    assert 'bilstm_1' not in loaded
    # Conv layers are charset-independent, so they still transfer.
    assert 'backbone_conv1a' in loaded


def test_ctc_loss_is_near_zero_for_a_perfect_alignment():
    """Pins the blank-index convention against keras.ops.ctc_loss's mask_index."""
    from keras import ops
    T, C = 6, 4
    logits = np.full((1, T, C), -10.0, dtype=np.float32)
    for t, c in enumerate([0, 1, 1, 0, 2, 0]):   # blank,1,1,blank,2,blank
        logits[0, t, c] = 10.0
    loss = float(ops.ctc_loss(np.array([[1, 2]], dtype=np.int32),
                              ops.convert_to_tensor(logits),
                              np.array([2], dtype=np.int32),
                              np.array([T], dtype=np.int32),
                              mask_index=cs.BLANK_IDX))
    assert abs(loss) < 1e-3


# ---------------------------------------------------------------- decode ---

def test_greedy_decode_collapses_repeats_and_strips_blank(cset):
    a, b = cset.encode('ක'), cset.encode('ම')
    ids = [cs.BLANK_IDX, a[0], a[0], cs.BLANK_IDX, b[0], cs.BLANK_IDX]
    probs = np.zeros((1, len(ids), cset.num_classes), dtype=np.float32)
    for t, i in enumerate(ids):
        probs[0, t, i] = 1.0
    assert decode.ctc_decode_greedy(probs, cset) == ['කම']


def test_greedy_decode_honours_input_lengths(cset):
    a = cset.encode('ක')[0]
    probs = np.zeros((1, 4, cset.num_classes), dtype=np.float32)
    probs[0, 0, a] = 1.0
    probs[0, 1:, cset.encode('ම')[0]] = 1.0   # junk beyond the real content
    assert decode.ctc_decode_greedy(probs, cset, input_lengths=[1]) == ['ක']
    assert decode.ctc_decode_greedy(probs, cset) == ['කම']


@pytest.mark.parametrize('a,b,expected', [
    ('', '', 0), ('abc', 'abc', 0), ('abc', 'abd', 1),
    ('abc', '', 3), ('kitten', 'sitting', 3), ('flaw', 'lawn', 2),
])
def test_levenshtein(a, b, expected):
    assert decode.levenshtein(a, b) == expected


def test_cer_is_corpus_level_not_mean_of_rates():
    # One 1-char line fully wrong, one 99-char line fully right.
    preds = ['x', 'a' * 99]
    refs = ['y', 'a' * 99]
    assert decode.cer(preds, refs) == pytest.approx(1 / 100)   # not (1.0 + 0.0) / 2


def test_cer_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        decode.cer(['a'], ['a', 'b'])


# ---------------------------------------------------------------- dataio ---

def test_decode_targets_slices_by_length_not_by_blank_value(cset):
    label = cset.encode('කම')
    padded = [label + [cs.BLANK_IDX] * 5]
    assert decode_targets(padded, [len(label)], cset) == ['කම']


def test_build_index_rejects_and_reports(tmp_path, cset):
    images = tmp_path / 'images'
    images.mkdir()
    Image.new('L', (200, 100), color=255).save(images / 'ok.png')
    Image.new('L', (preprocess.MAX_WIDTH * 3, 64), color=255).save(images / 'wide.png')
    Image.new('L', (200, 100), color=255).save(images / 'badchar.png')

    rows = [('ok', 'කම'), ('wide', 'කම'), ('badchar', 'abcd'), ('gone', 'කම')]
    samples, report = build_index(rows, str(images), cset)

    assert report.total == 4
    assert report.kept == 1
    assert report.too_wide == 1
    assert report.out_of_charset == 1
    assert report.missing_file == 1
    assert [os.path.basename(s[0]) for s in samples] == ['ok.png']
    assert 'kept 1/4' in report.summary()


def test_build_index_rejects_label_longer_than_timestep_budget(tmp_path, cset):
    images = tmp_path / 'images'
    images.mkdir()
    # 64px wide after resize -> 16 timesteps, far short of a 60-char label.
    Image.new('L', (64, 64), color=255).save(images / 'tiny.png')
    rows = [('tiny', 'ක' * 60)]
    samples, report = build_index(rows, str(images), cset)
    assert samples == []
    assert report.too_few_timesteps == 1

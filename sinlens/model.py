"""The SinLens CRNN. Defined once, used by both notebooks and the Flask app.

Changes from the original notebook definition, and why:

1. `backbone_pool3` is (2, 1) instead of (2, 2). Height still collapses 64 -> 8,
   but width is no longer halved a third time, so horizontal downsampling is /4
   rather than /8. At MAX_WIDTH=1024 that is 256 CTC timesteps instead of 96.
   96 frames could not represent the longer printed lines at all, which capped
   what printed pretraining could ever teach.

2. Width is dynamic (`None`). The original read a static width out of the graph
   inside `Reshape`, pinning the model to exactly one input width and blocking
   width bucketing. Height stays fixed at 64, so the reshape feature dimension
   (8 * 128 = 1024) is still static and `bilstm_1` is unchanged in shape.

3. `ctc_out` emits **logits, not softmax**. Keras 3 removed
   `keras.backend.ctc_batch_cost`; its replacement `keras.ops.ctc_loss` expects
   logits and applies its own log-softmax. Feeding it probabilities silently
   trains against a wrong objective rather than raising. Use `predict_probs`
   for anything that needs a distribution.

4. Blank is index 0 (see sinlens.charset), matching `keras.ops.ctc_loss`'s
   `mask_index=0` default and pyctcdecode's convention.
"""

import keras
from keras import layers

from .preprocess import IMG_HEIGHT, DOWNSAMPLE_FACTOR


def _backbone(inp, height):
    """Conv stack shared by build_crnn and build_backbone_only.

    Kept as one function so the two never drift; a structural difference between
    them silently breaks weight loading, because Keras 3 `.weights.h5` matches
    layers by position in the model graph, not by layer name.
    """
    x = layers.Conv2D(32, 3, padding='same', name='backbone_conv1a')(inp)
    x = layers.BatchNormalization(name='backbone_bn1a')(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, 3, padding='same', name='backbone_conv1b')(x)
    x = layers.BatchNormalization(name='backbone_bn1b')(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPool2D((2, 2), name='backbone_pool1')(x)

    x = layers.Conv2D(64, 3, padding='same', name='backbone_conv2a')(x)
    x = layers.BatchNormalization(name='backbone_bn2a')(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, 3, padding='same', name='backbone_conv2b')(x)
    x = layers.BatchNormalization(name='backbone_bn2b')(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPool2D((2, 2), name='backbone_pool2')(x)

    x = layers.Conv2D(128, 3, padding='same', name='backbone_conv3a')(x)
    x = layers.BatchNormalization(name='backbone_bn3a')(x)
    x = layers.Activation('relu')(x)
    # (2, 1): pool height, preserve width -> 4x total horizontal downsampling.
    return layers.MaxPool2D((2, 1), name='backbone_pool3')(x)


def build_backbone_only(height=IMG_HEIGHT, width=None, name='sinlens_backbone'):
    """Just the conv stack, for loading a backbone-only checkpoint.

    The old `dataset454_backbone.weights.h5` contains only the conv layers, so
    it cannot be loaded into a full CRNN: Keras 3 matches weights structurally,
    and the CRNN has BiLSTM and Dense layers the file knows nothing about.
    """
    inp = keras.Input(shape=(height, width, 1), name='backbone_input')
    return keras.Model(inp, _backbone(inp, height), name=name)


def build_crnn(num_classes, height=IMG_HEIGHT, width=None, name='sinlens_crnn'):
    """CNN backbone + 2x BiLSTM + linear CTC head.

    `width=None` builds a width-agnostic model, which is what training and
    serving both want. Pass a concrete width only when you need a static graph
    (e.g. exporting, or asserting timestep counts in tests).
    """
    inp = keras.Input(shape=(height, width, 1), name='backbone_input')
    x = _backbone(inp, height)

    # (batch, h/8, w/4, 128) -> (batch, w/4, h/8 * 128)
    x = layers.Permute((2, 1, 3), name='swap_h_w')(x)
    feat_dim = (height // 8) * 128
    x = layers.Reshape((-1, feat_dim), name='reshape_to_seq')(x)

    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True), name='bilstm_1')(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True), name='bilstm_2')(x)

    # Logits. Softmax is applied by the decoder, never here.
    out = layers.Dense(num_classes, name='ctc_out')(x)

    return keras.Model(inp, out, name=name)


def predict_logits(model, x, **kwargs):
    return model.predict(x, **kwargs)


def predict_probs(model, x, **kwargs):
    """Softmax over the class axis, for decoding and for pyctcdecode."""
    import numpy as np
    logits = model.predict(x, **kwargs)
    logits = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=-1, keepdims=True)


def timestep_count(width, downsample=DOWNSAMPLE_FACTOR):
    return width // downsample


def _copy_matching_layers(source, model):
    """Copy weights from `source` into `model` for layers that match by name."""
    loaded, skipped = [], []
    for layer in source.layers:
        if not layer.weights:
            continue
        try:
            target = model.get_layer(layer.name)
        except ValueError:
            skipped.append((layer.name, 'no such layer in target'))
            continue
        src_shapes = [tuple(w.shape) for w in layer.weights]
        dst_shapes = [tuple(w.shape) for w in target.weights]
        if src_shapes != dst_shapes:
            skipped.append((layer.name, f'shape {src_shapes} != {dst_shapes}'))
            continue
        target.set_weights(layer.get_weights())
        loaded.append(layer.name)
    return loaded, skipped


def load_transferable_weights(model, weights_path, verbose=True):
    """Load a checkpoint into `model`, handling both checkpoint shapes.

    Two kinds of file are passed here:

    * a **full CRNN** checkpoint (stage-1 printed pretraining), where
      `bilstm_1`, `bilstm_2` and `ctc_out` come across as well as the conv
      layers. That transfer is the point of stage 1 — the sequence model and the
      CTC alignment prior are the expensive parts, and 799 handwritten lines
      cannot learn them from scratch. The frozen shared charset is what lets
      `ctc_out` transfer directly.

    * a **backbone-only** checkpoint (the older `dataset454_backbone.weights.h5`),
      which contains conv layers and nothing else.

    These cannot be loaded the same way. Keras 3 `.weights.h5` matches weights by
    position in the model graph rather than by layer name, so loading a
    backbone-only file into a full CRNN raises
    "Layer 'lstm_cell' expected 3 variables, but received 0". The fix is to load
    it into a model with the matching structure and then copy across by name.
    """
    height = model.input_shape[1]

    # Full-CRNN checkpoint: structure matches, load directly into a clone.
    try:
        source = keras.models.clone_model(model)
        source.load_weights(weights_path)
    except (ValueError, KeyError) as full_error:
        # Backbone-only checkpoint: load into a conv-only model instead.
        try:
            source = build_backbone_only(height=height)
            source.load_weights(weights_path)
            if verbose:
                print('loaded conv layers only, as a backbone warm start.')
                print(f'  (it did not load as a full CRNN: {full_error})')
                print('  If you expected the BiLSTM and CTC head to transfer, this '
                      'checkpoint\n  has a different class count or architecture — '
                      'check that charset.json\n  matches the one stage 1 was '
                      'trained with.')
        except (ValueError, KeyError) as backbone_error:
            raise ValueError(
                f'{weights_path} matches neither the full CRNN nor the backbone.\n'
                f'  as full CRNN: {full_error}\n'
                f'  as backbone : {backbone_error}') from None

    loaded, skipped = _copy_matching_layers(source, model)

    if verbose:
        print(f'transferred {len(loaded)} layers: {", ".join(loaded)}')
        for name, why in skipped:
            print(f'  SKIPPED {name}: {why}')
    return loaded, skipped

"""CTC training loop, shared by printed pretraining and handwritten fine-tuning.

Replaces notebook cells 16 and 17. Differences from the original loop, each
tied to a specific failure in the 56.94% run:

* **Selection on val CER, not val loss.** The old loop checkpointed on CTC
  loss. Loss and CER decouple badly with 799 training samples, and the old run
  ended with train_loss 4.36 against val_loss 42.69 -- a model chosen on that
  signal is not the model with the best transcriptions.

* **A real validation set.** The old loop passed the test set as validation and
  then reported on it, making the headline number test-selected.

* **AdamW, cosine schedule with warmup, gradient clipping 5.0** (CER plan item
  5), replacing plain Adam with ReduceLROnPlateau.

* **`keras.ops.ctc_loss` on logits.** `keras.backend.ctc_batch_cost` was
  removed in Keras 3 and the old cell would now raise. The replacement expects
  logits and defaults blank to index 0, which is why the model head is linear
  and the charset reserves 0.

* **Resumable and logged to file.** Colab free tier drops sessions; state is
  written every epoch so a drop costs one epoch, not the run.
"""

import json
import logging
import os
import sys
import time

import keras
import numpy as np
import tensorflow as tf
from keras import ops

from .charset import BLANK_IDX
from .dataio import decode_targets
from .decode import cer as corpus_cer
from .decode import ctc_decode_greedy


def get_logger(log_path, name='sinlens'):
    """Logger that writes to both stdout and a file, per the tee convention."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s %(message)s', '%H:%M:%S')

    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # Colab's own logging config otherwise swallows or duplicates these.
    logger.propagate = False
    return logger


def close_logger(logger):
    """Release the log file. Windows will not delete a file with an open handle."""
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def make_optimizer(steps_per_epoch, epochs, peak_lr=1e-3, warmup_epochs=1,
                   weight_decay=1e-4, clipnorm=5.0, final_lr_fraction=0.02):
    """AdamW + cosine decay with linear warmup, gradients clipped globally."""
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(steps_per_epoch * warmup_epochs))
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=peak_lr / 100.0,
        decay_steps=max(1, total_steps - warmup_steps),
        alpha=final_lr_fraction,
        warmup_target=peak_lr,
        warmup_steps=warmup_steps,
    )
    return keras.optimizers.AdamW(learning_rate=schedule,
                                  weight_decay=weight_decay,
                                  global_clipnorm=clipnorm)


def ctc_loss(labels, logits, input_lengths, label_lengths):
    """Mean CTC loss over the batch. `logits` must NOT be softmaxed."""
    return ops.mean(ops.ctc_loss(labels, logits, label_lengths, input_lengths,
                                 mask_index=BLANK_IDX))


def make_steps(model, optimizer):
    """Compiled train/eval steps. Rebuild these whenever trainability changes."""

    @tf.function
    def train_step(images, labels, input_lengths, label_lengths):
        with tf.GradientTape() as tape:
            logits = model(images, training=True)
            loss = ctc_loss(labels, logits, input_lengths, label_lengths)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function
    def eval_step(images, labels, input_lengths, label_lengths):
        logits = model(images, training=False)
        return ctc_loss(labels, logits, input_lengths, label_lengths), logits

    return train_step, eval_step


def _softmax(logits):
    logits = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=-1, keepdims=True)


def evaluate(model, dataset, charset, eval_step=None, max_batches=None):
    """Return (mean loss, corpus CER, predictions, references)."""
    losses, preds, refs = [], [], []
    for i, (images, labels, input_lengths, label_lengths) in enumerate(dataset):
        if max_batches is not None and i >= max_batches:
            break
        if eval_step is not None:
            loss, logits = eval_step(images, labels, input_lengths, label_lengths)
            losses.append(float(loss))
            logits = np.asarray(logits)
        else:
            logits = model.predict(images, verbose=0)

        preds.extend(ctc_decode_greedy(_softmax(logits), charset,
                                       input_lengths=np.asarray(input_lengths)))
        refs.extend(decode_targets(labels, label_lengths, charset))

    return (float(np.mean(losses)) if losses else float('nan'),
            corpus_cer(preds, refs), preds, refs)


class Trainer:
    """Train a CRNN with CTC, selecting on validation CER.

    `checkpoint_dir` should be on Drive so a dropped Colab session survives.
    Only the best-CER weights are kept, per the project's disk constraints.
    """

    def __init__(self, model, charset, checkpoint_dir, run_name,
                 steps_per_epoch, epochs, peak_lr=1e-3, warmup_epochs=1,
                 weight_decay=1e-4, clipnorm=5.0, patience=12, logger=None):
        self.model = model
        self.charset = charset
        self.checkpoint_dir = checkpoint_dir
        self.run_name = run_name
        self.epochs = epochs
        self.patience = patience

        os.makedirs(checkpoint_dir, exist_ok=True)
        # Two checkpoints, deliberately: `best` is the deliverable (selected on
        # val CER), `last` exists only so a dropped Colab session resumes from
        # where it stopped rather than from the best epoch. Resuming from
        # `best` would silently rewind training and re-walk the LR schedule.
        self.weights_path = os.path.join(checkpoint_dir, f'{run_name}.weights.h5')
        self.last_weights_path = os.path.join(checkpoint_dir, f'{run_name}.last.weights.h5')
        self.state_path = os.path.join(checkpoint_dir, f'{run_name}.state.json')
        self.log_path = os.path.join(checkpoint_dir, f'{run_name}_training_log.txt')

        self.log = logger or get_logger(self.log_path, name=run_name)
        self.optimizer = make_optimizer(steps_per_epoch, epochs, peak_lr,
                                        warmup_epochs, weight_decay, clipnorm)
        self.train_step, self.eval_step = make_steps(model, self.optimizer)

        self.start_epoch = 0
        self.best_cer = float('inf')
        self.history = []

    def maybe_resume(self):
        """Restore the *last* weights and the epoch counter after a session drop."""
        if not (os.path.exists(self.state_path) and os.path.exists(self.last_weights_path)):
            return False
        with open(self.state_path, encoding='utf-8') as f:
            state = json.load(f)
        self.model.load_weights(self.last_weights_path)
        self.start_epoch = state['epoch'] + 1
        self.best_cer = state['best_cer']
        self.history = state.get('history', [])

        # Fast-forward the LR schedule; it is a function of optimizer.iterations,
        # so resuming without this restarts warmup and undoes the decay.
        self.optimizer.iterations.assign(state.get('global_step', 0))
        self.log.info('resumed at epoch %d, step %d (best val CER %.2f%%)',
                      self.start_epoch, state.get('global_step', 0), self.best_cer * 100)
        return True

    def _save_state(self, epoch):
        self.model.save_weights(self.last_weights_path)
        with open(self.state_path, 'w', encoding='utf-8') as f:
            json.dump({'epoch': epoch,
                       'best_cer': self.best_cer,
                       'global_step': int(ops.convert_to_numpy(self.optimizer.iterations)),
                       'run_name': self.run_name,
                       'history': self.history}, f, indent=2)

    def _save_best(self):
        self.model.save_weights(self.weights_path)

    def fit(self, train_ds, val_ds):
        bad_epochs = 0
        for epoch in range(self.start_epoch, self.epochs):
            t0 = time.time()

            losses = []
            for batch in train_ds:
                losses.append(float(self.train_step(*batch)))
            train_loss = float(np.mean(losses)) if losses else float('nan')

            val_loss, val_cer, preds, refs = evaluate(
                self.model, val_ds, self.charset, self.eval_step)

            lr = float(ops.convert_to_numpy(
                self.optimizer.learning_rate(self.optimizer.iterations)
                if callable(self.optimizer.learning_rate)
                else self.optimizer.learning_rate))

            improved = val_cer < self.best_cer
            self.history.append({'epoch': epoch, 'train_loss': train_loss,
                                 'val_loss': val_loss, 'val_cer': val_cer, 'lr': lr})
            self.log.info(
                'epoch %3d/%d  train_loss %8.4f  val_loss %8.4f  val_CER %6.2f%%  '
                'lr %.2e  %5.1fs%s',
                epoch + 1, self.epochs, train_loss, val_loss, val_cer * 100, lr,
                time.time() - t0, '  <- best' if improved else '')

            if improved:
                self.best_cer = val_cer
                bad_epochs = 0
                self._save_best()
                for p, r in list(zip(preds, refs))[:2]:
                    self.log.info('    ref  %s', r)
                    self.log.info('    pred %s', p)
            else:
                bad_epochs += 1

            # Always checkpoint progress so a resume does not redo finished
            # epochs. This touches `last`, never `best`.
            self._save_state(epoch)

            if bad_epochs >= self.patience:
                self.log.info('early stop: no val CER improvement for %d epochs',
                              self.patience)
                break

        self.log.info('best val CER %.2f%% -> %s', self.best_cer * 100, self.weights_path)
        return self.history

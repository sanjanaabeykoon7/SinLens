"""Two-epoch CPU smoke test of the full training path on real handwritten data.

Catches the class of failure that wastes a Colab session: a shape mismatch, a
CTC length violation, or a Keras 3 API change that only surfaces on the first
gradient step. Runs on a handful of samples so it finishes on a laptop CPU.

    python scripts/smoke_train.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import augment, charset as cs                          # noqa: E402
from sinlens.dataio import build_index, load_split, make_dataset, read_labels  # noqa: E402
from sinlens.model import build_crnn                                # noqa: E402
from sinlens.train import Trainer, close_logger, evaluate, get_logger  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), '..')
N_TRAIN, N_VAL, BATCH, EPOCHS = 24, 8, 4, 2


def main():
    charset = cs.load()
    print(charset)

    rows = read_labels(os.path.join(REPO, 'data/train/hw_labels.csv'))
    split = load_split(os.path.join(REPO, 'sinlens/hw_split.json'))
    images = os.path.join(REPO, 'data/train/handwritten')

    train_rows = [r for r in rows if split.get(r[0]) == 'train'][:N_TRAIN]
    val_rows = [r for r in rows if split.get(r[0]) == 'val'][:N_VAL]

    train_s, train_report = build_index(train_rows, images, charset)
    val_s, val_report = build_index(val_rows, images, charset)
    print('\ntrain index:\n' + train_report.summary())
    print('val index:\n' + val_report.summary())

    if not train_s or not val_s:
        sys.exit('no usable samples; check the split and image directory')

    max_label_len = max(len(l) for _, l, _ in train_s + val_s)
    augmenter = augment.build_augmenter('medium', seed=0)
    print(f'\naugmentation backend: '
          f'{"albumentations " + str(augment.ALBUMENTATIONS_VERSION) if augment.HAS_ALBUMENTATIONS else "numpy fallback"}')

    train_ds = make_dataset(train_s, charset, batch_size=BATCH,
                            max_label_len=max_label_len, augment_fn=augmenter, seed=0)
    val_ds = make_dataset(val_s, charset, batch_size=BATCH,
                          max_label_len=max_label_len, shuffle=False)

    model = build_crnn(charset.num_classes, width=None)
    print(f'\nmodel params: {model.count_params():,}')

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        logger = get_logger(os.path.join(tmp, 'smoke.log'), 'smoke')
        try:
            trainer = Trainer(
                model=model, charset=charset, checkpoint_dir=tmp, run_name='smoke',
                steps_per_epoch=max(1, len(train_s) // BATCH), epochs=EPOCHS,
                peak_lr=1e-3, warmup_epochs=1, patience=99, logger=logger,
            )
            trainer.fit(train_ds, val_ds)

            loss, cer_score, preds, refs = evaluate(model, val_ds, charset)
            print(f'\nfinal val CER {cer_score * 100:.2f}% on {len(refs)} samples')
            print('(an untrained 2-epoch model near or above 100% CER is expected;')
            print(' this test checks that the path runs, not that it learns)')

            assert os.path.exists(trainer.weights_path), 'best checkpoint was not written'
            assert os.path.exists(trainer.last_weights_path), 'resume weights not written'
            assert os.path.exists(trainer.state_path), 'resume state was not written'

            # Resume must pick up at the next epoch, not restart the schedule.
            resumed = Trainer(
                model=build_crnn(charset.num_classes, width=None), charset=charset,
                checkpoint_dir=tmp, run_name='smoke',
                steps_per_epoch=max(1, len(train_s) // BATCH), epochs=EPOCHS,
                peak_lr=1e-3, warmup_epochs=1, patience=99, logger=logger,
            )
            assert resumed.maybe_resume(), 'resume failed to find its state'
            assert resumed.start_epoch == EPOCHS, f'resumed at epoch {resumed.start_epoch}'
            print('OK: resume restored epoch counter and LR schedule position.')

            print('\nOK: forward, CTC loss, backward, val CER, checkpointing, resume.')
        finally:
            close_logger(logger)


if __name__ == '__main__':
    main()

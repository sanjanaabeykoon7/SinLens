"""Generate the frozen data/hw_split.json (handwritten train / val).

The original notebook had no validation split: it checkpointed on the 227-image
test set and then reported CER on that same set, so the published 56.94% is a
test-selected number. This script carves a validation split out of the 908
training images so that model selection never touches the test set.

The split is written to disk and committed so that every experiment, on every
machine, uses the identical partition. Comparing two runs that disagree about
which images are in val is meaningless at this data size.

It lives in `sinlens/` rather than `data/` because `data/` is gitignored, and
because it is frozen experiment config that has to be committed and synced to
Colab alongside charset.json, not a dataset artifact.
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter

REPO = os.path.join(os.path.dirname(__file__), '..')
TRAIN_CSV = os.path.join(REPO, 'data/train/hw_labels.csv')
OUT_PATH = os.path.join(REPO, 'sinlens/hw_split.json')

SEED = 1337
VAL_FRACTION = 0.12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-fraction', type=float, default=VAL_FRACTION)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing split (makes past runs incomparable)')
    args = ap.parse_args()

    if os.path.exists(OUT_PATH) and not args.force:
        sys.exit(f'{OUT_PATH} already exists. The split is frozen so that runs stay '
                 'comparable; pass --force only if you accept invalidating past results.')

    with open(TRAIN_CSV, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    names = sorted(r['file_name'] for r in rows)  # sort first: os listing order is not stable
    rng = random.Random(args.seed)
    rng.shuffle(names)

    n_val = round(len(names) * args.val_fraction)
    val = set(names[:n_val])

    split = {n: ('val' if n in val else 'train') for n in sorted(names)}

    lengths = {r['file_name']: len(str(r['text'])) for r in rows}
    payload = {
        'seed': args.seed,
        'val_fraction': args.val_fraction,
        'counts': dict(Counter(split.values())),
        'note': 'handwritten train/val split; the 227 images in data/test are held out entirely',
        'split': split,
    }
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    for name in ('train', 'val'):
        ls = sorted(lengths[n] for n, s in split.items() if s == name)
        print(f'{name:5s} n={len(ls):4d}  label len min={ls[0]} median={ls[len(ls) // 2]} max={ls[-1]}')
    print(f'\nWrote {OUT_PATH}')


if __name__ == '__main__':
    main()

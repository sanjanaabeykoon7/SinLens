"""Freeze a 30,000-line printed train/val split for Tesseract LSTM training.

The original printed fine-tune (`sin_sinlens_v4`) was given one list file and
no `--eval_listfile`, so it had no validation set at all and selected its final
model on *training* BCER. This builds the split that fixes that: 27,000 train /
3,000 validation, drawn from the encoding-clean pool and frozen by seed so the
run is reproducible.

Costs no disk: the .lstmf files already exist under output/printed_train, and
this only writes list files pointing at them.

    python scripts/build_printed_train_val.py
"""

import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / 'output' / 'printed_lstmf_clean.txt'
OUT = ROOT / 'output'
SEED = 20260822
N_TOTAL, N_VAL = 30000, 3000


def to_windows(path):
    """WSL path -> Windows path, for existence checks from this side."""
    p = path.strip()
    if p.startswith('/mnt/'):
        return str(Path(f'{p[5].upper()}:/' + p[7:]))
    return str(Path(p))


def to_wsl(path):
    """Windows path -> WSL path. The list files are consumed by lstmtraining
    running under WSL Ubuntu: its tesseract is 5.3.4, the version that wrote
    these .lstmf files. The native 5.5.0 binary cannot read them at all
    ("Deserialize header failed" on every one), and regenerating 30k of them
    would cost ~2GB and over an hour for nothing."""
    p = str(path).replace(chr(92), '/')
    if len(p) > 1 and p[1] == ':':
        return '/mnt/' + p[0].lower() + p[2:]
    return p


def main():
    pool = [to_windows(l) for l in CLEAN.read_text(encoding='utf-8').splitlines() if l.strip()]
    pool = [p for p in pool if os.path.exists(p)]
    if len(pool) < N_TOTAL:
        raise SystemExit(f'only {len(pool)} usable .lstmf files, need {N_TOTAL}')

    rng = random.Random(SEED)
    subset = rng.sample(sorted(pool), N_TOTAL)     # sorted first: os.listdir order is not stable
    rng.shuffle(subset)
    val, train = subset[:N_VAL], subset[N_VAL:]

    # LF endings and no BOM: lstmtraining reads each line as a literal path.
    for name, items in (('printed_v5_train.txt', train), ('printed_v5_val.txt', val)):
        text = chr(10).join(to_wsl(q) for q in items) + chr(10)
        (OUT / name).write_bytes(text.encode('utf-8'))
    (OUT / 'printed_v5_split.json').write_text(json.dumps({
        'seed': SEED,
        'pool_size': len(pool),
        'train': len(train),
        'val': len(val),
        'train_stems': sorted(Path(p).stem for p in train)[:3],
        'val_stems': sorted(Path(p).stem for p in val)[:3],
    }, indent=2), encoding='utf-8')

    assert not (set(train) & set(val)), 'train/val overlap'
    print(f'pool {len(pool)} -> train {len(train)} / val {len(val)}')


if __name__ == '__main__':
    main()

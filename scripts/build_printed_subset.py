"""Select the printed pretraining subset (CER plan, Phase 2 stage 1).

Selection rule, deterministic given the frozen charset, the images, and --seed:

    keep a printed line iff
        every character is in sinlens/charset.json
        and its height-64 resized width <= MAX_WIDTH   (no truncation, ever)
        and it has enough CTC timesteps for its label
    then sample --n of them.

The width filter is the point of this script. 74% of the printed corpus resizes
to more than the old 768px cap, and the old pipeline cut those lines while
keeping their full transcription. Pretraining on that teaches the model to
invent the 60% of the line it was never shown, which is worse than not
pretraining at all. Selecting from the lines that *fit* costs nothing here
because ~34k qualify at 1024px and only 30k are needed.

A side benefit: the qualifying lines are the shorter ones (label median 29 vs
53 for the full corpus), which sits closer to the handwritten target domain
(median 14) and narrows the length-distribution gap the transfer has to cross.

Writes a manifest to output/ (gitignored, regenerable, copy to Drive for Colab).
"""

import argparse
import csv
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sinlens import charset as cs                                    # noqa: E402
from sinlens.preprocess import (IMG_HEIGHT, MAX_WIDTH,               # noqa: E402
                                min_timesteps_for_label, timesteps_for)

REPO = os.path.join(os.path.dirname(__file__), '..')
LABELS = os.path.join(REPO, 'data/train/printed_labels.csv')
IMAGES = os.path.join(REPO, 'data/train/printed')
WIDTH_CACHE = os.path.join(REPO, 'output/printed_widths.json')
MANIFEST = os.path.join(REPO, 'output/printed_subset_manifest.csv')


def probe_width(name):
    """Resized-to-height-64 width, from the image header only (no pixel decode)."""
    path = os.path.join(IMAGES, name + '.png')
    try:
        with Image.open(path) as im:
            w, h = im.size
    except (FileNotFoundError, OSError):
        return name, None
    if h == 0:
        return name, None
    return name, max(1, int(round(w * (IMG_HEIGHT / h))))


def load_or_build_width_cache(names, workers=16):
    if os.path.exists(WIDTH_CACHE):
        with open(WIDTH_CACHE, encoding='utf-8') as f:
            cache = json.load(f)
        if set(cache) >= set(names):
            print(f'width cache hit ({len(cache)} entries)')
            return cache
        print('width cache is stale, rebuilding')

    print(f'probing {len(names)} image headers with {workers} threads...')
    cache = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (name, width) in enumerate(pool.map(probe_width, names), 1):
            if width is not None:
                cache[name] = width
            if i % 10000 == 0:
                print(f'  {i}/{len(names)}')
    os.makedirs(os.path.dirname(WIDTH_CACHE), exist_ok=True)
    with open(WIDTH_CACHE, 'w', encoding='utf-8') as f:
        json.dump(cache, f)
    print(f'wrote {WIDTH_CACHE}')
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30000, help='training subset size')
    ap.add_argument('--n-val', type=int, default=2000, help='held-out val for stage 1')
    ap.add_argument('--max-width', type=int, default=MAX_WIDTH)
    ap.add_argument('--seed', type=int, default=1337)
    args = ap.parse_args()

    charset = cs.load()
    print(f'{charset}\n')

    with open(LABELS, encoding='utf-8') as f:
        rows = [(r['file_name'], str(r['text'])) for r in csv.DictReader(f)]
    print(f'printed train corpus: {len(rows)} lines')

    widths = load_or_build_width_cache([n for n, _ in rows])

    stats = {'missing': 0, 'out_of_charset': 0, 'too_wide': 0, 'too_few_timesteps': 0}
    eligible = []
    for name, text in rows:
        width = widths.get(name)
        if width is None:
            stats['missing'] += 1
        elif not charset.covers(text):
            stats['out_of_charset'] += 1
        elif width > args.max_width:
            stats['too_wide'] += 1
        elif timesteps_for(width) < min_timesteps_for_label(charset.encode(text)):
            stats['too_few_timesteps'] += 1
        else:
            eligible.append((name, text, width))

    print(f'\neligible at max_width={args.max_width}: {len(eligible)} '
          f'({len(eligible) / len(rows) * 100:.1f}%)')
    for k, v in stats.items():
        print(f'  excluded {v:6d}  {k}')

    need = args.n + args.n_val
    if len(eligible) < need:
        sys.exit(f'\nonly {len(eligible)} eligible but {need} requested. '
                 f'Raise --max-width (1280 -> ~50k, 1536 -> ~67k) or lower --n.')

    rng = random.Random(args.seed)
    eligible.sort()                      # stable order before sampling
    picked = rng.sample(eligible, need)
    val, train = picked[:args.n_val], picked[args.n_val:]

    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(MANIFEST, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['file_name', 'text', 'resized_width', 'split'])
        for split, part in (('train', train), ('val', val)):
            for name, text, width in part:
                w.writerow([name, text, width, split])

    for label, part in (('train', train), ('val', val)):
        lens = sorted(len(t) for _, t, _ in part)
        ws = sorted(width for _, _, width in part)
        print(f'\n{label}: n={len(part)}')
        print(f'  label len  median={lens[len(lens) // 2]} max={lens[-1]}')
        print(f'  width      median={ws[len(ws) // 2]} max={ws[-1]}')
        print(f'  timesteps  min={timesteps_for(ws[0])} (budget at max_width='
              f'{timesteps_for(args.max_width)})')

    worst = max(train + val, key=lambda r: min_timesteps_for_label(charset.encode(r[1])))
    need_ts = min_timesteps_for_label(charset.encode(worst[1]))
    print(f'\ntightest CTC fit: label needs {need_ts} timesteps, '
          f'image supplies {timesteps_for(worst[2])}')
    print(f'\nWrote {MANIFEST}')


if __name__ == '__main__':
    main()

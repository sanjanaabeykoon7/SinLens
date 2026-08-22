"""Two-curve training plot for the printed model: train BCER vs validation CER.

`lstmtraining --eval_listfile` writes no eval lines to its log (verified: zero
in output/training_v5_log.txt), so the validation curve is produced afterwards
by running lstmeval on saved checkpoints -- the same way tesstrain builds its
lstmeval.tsv. Curve points come from output/printed_v5_valcurve.tsv.

    python scripts/plot_printed_v5_curves.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CURVE = ROOT / 'output' / 'printed_v5_valcurve.tsv'
OUT = ROOT / 'output' / 'printed_v5_training_curves.png'


def main():
    with open(CURVE, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh, delimiter='\t'))
    it = [int(r['iteration']) for r in rows]
    train = [float(r['train_bcer']) for r in rows]
    val = [float(r['eval_bcer']) for r in rows]

    best_i = min(range(len(val)), key=lambda i: val[i])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(it, train, label='train', color='tab:blue')
    ax1.plot(it, val, label='validation', color='tab:orange')
    ax1.set_title('Character error rate (%)')
    ax1.set_xlabel('iteration')
    ax1.set_ylabel('CER %')
    ax1.legend()
    ax1.grid(alpha=.25)

    ax2.plot(it, val, color='crimson', label='validation CER')
    ax2.scatter([it[best_i]], [val[best_i]], color='crimson', zorder=5)
    ax2.annotate(f'best {val[best_i]:.2f}%\n@ {it[best_i]:,}',
                 (it[best_i], val[best_i]), textcoords='offset points',
                 xytext=(-70, 18), color='crimson')
    ax2.set_title('Validation CER (%) — the selection metric')
    ax2.set_xlabel('iteration')
    ax2.set_ylabel('CER %')
    ax2.grid(alpha=.25)

    fig.suptitle('SinLens printed model — 30,000 line images (27k train / 3k val), '
                 '30,000 iterations', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f'wrote {OUT}')
    print(f'best validation CER {val[best_i]:.2f}% at iteration {it[best_i]:,} '
          f'(train {train[best_i]:.2f}%)')


if __name__ == '__main__':
    main()

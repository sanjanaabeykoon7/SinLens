"""Generate the frozen sinlens/charset.json. Run once.

Rule (from the CER plan, plus one refinement):
    charset = all handwritten characters
            u every character in the Sinhala Unicode block (U+0D80-U+0DFF)
            u other printed characters with corpus count >= MIN_PRINTED_COUNT
            - mojibake / control characters

Handwritten characters are kept unconditionally regardless of frequency: the
handwritten set is the target domain and only has ~1.1k lines, so a rare
character there is signal, not noise. Printed contributes 90k lines of mostly
clean Sinhala plus a long tail of Latin and symbol junk, which the frequency
floor removes.

The Sinhala block is exempt from the frequency floor. A plain count cutoff
discards genuine but rare script characters (visarga, ai, gayanukitta, the
ru-vowel signs), and a Sinhala OCR system that is structurally incapable of
emitting a Sinhala codepoint is not defensible. The cost is a handful of extra
softmax classes.
"""

import argparse
import csv
import os
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sinlens import charset as cs  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), '..')
HW_CSVS = ['data/train/hw_labels.csv', 'data/test/hw_labels.csv']
PRINTED_CSVS = ['data/train/printed_labels.csv', 'data/test/printed_labels.csv']

MIN_PRINTED_COUNT = 100

# U+FFFD plus anything that survived a bad decode; these are never real labels.
EXPLICIT_EXCLUDE = {'�', '\x85', '\x8d', '\xad'}


def is_sinhala(ch):
    return 0x0D80 <= ord(ch) <= 0x0DFF


def is_junk(ch):
    """Reject replacement chars, control chars, and format/private-use codepoints."""
    if ch in EXPLICIT_EXCLUDE:
        return True
    cat = unicodedata.category(ch)
    # Cc control, Cf format, Co private use, Cs surrogate, Cn unassigned.
    # Zero-width joiner (U+200D, category Cf) is genuinely meaningful in Sinhala
    # conjunct formation, so it is exempted.
    if ch == '‍':
        return False
    return cat.startswith('C')


def read_texts(rel_paths):
    texts = []
    for rel in rel_paths:
        path = os.path.join(REPO, rel)
        with open(path, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                texts.append(str(row['text']))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-printed-count', type=int, default=MIN_PRINTED_COUNT)
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing charset.json (invalidates all checkpoints)')
    args = ap.parse_args()

    if os.path.exists(cs.CHARSET_PATH) and not args.force:
        sys.exit(f'{cs.CHARSET_PATH} already exists. The charset is frozen by design; '
                 'pass --force only if you intend to invalidate every checkpoint.')

    hw_texts = read_texts(HW_CSVS)
    printed_texts = read_texts(PRINTED_CSVS)

    hw_counts = Counter(''.join(hw_texts))
    printed_counts = Counter(''.join(printed_texts))

    hw_chars = {c for c in hw_counts if not is_junk(c)}
    sinhala_chars = {c for c in printed_counts if is_sinhala(c) and not is_junk(c)}
    printed_kept = {c for c, n in printed_counts.items()
                    if n >= args.min_printed_count and not is_junk(c)}
    printed_dropped = {c for c in printed_counts
                       if c not in printed_kept and c not in hw_chars and c not in sinhala_chars}

    chars = sorted(hw_chars | sinhala_chars | printed_kept)
    charset = cs.Charset(chars)

    note = (f'hw={len(hw_chars)} sinhala-block={len(sinhala_chars)} '
            f'printed>={args.min_printed_count}:{len(printed_kept)} '
            f'union={len(chars)}; blank at 0')
    cs.save(charset, note=note)

    rescued = sorted(sinhala_chars - hw_chars - printed_kept)
    print(f'handwritten chars (all kept):     {len(hw_chars)}')
    print(f'Sinhala-block chars (all kept):   {len(sinhala_chars)}')
    print(f'printed chars >= {args.min_printed_count} occurrences: {len(printed_kept)}')
    print(f'  rare Sinhala rescued by the block exemption: {"".join(rescued)!r}')
    print(f'frozen charset:                   {len(chars)} chars -> {charset.num_classes} classes')
    print()
    print('dropped from printed (rare or junk):')
    print('  ' + repr(''.join(sorted(printed_dropped))))
    print()

    # Coverage: how much of each corpus survives intact.
    for name, texts in (('handwritten', hw_texts), ('printed', printed_texts)):
        full = sum(1 for t in texts if charset.covers(t))
        print(f'{name:12s} lines fully in-charset: {full}/{len(texts)} = {full / len(texts) * 100:.1f}%')

    print(f'\nWrote {cs.CHARSET_PATH}')


if __name__ == '__main__':
    main()

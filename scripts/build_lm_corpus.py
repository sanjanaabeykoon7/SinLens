"""Prepare the Sinhala text corpus for the CTC language model (CER plan item 4).

Uses the 100k transcription lines already in the repo
(`data/*/printed_labels.csv`) rather than scraping. They are the right script,
domain-adjacent to the handwritten task, and cost nothing to obtain.

Emits two files:

  lm_corpus_char.txt   characters space-separated, word boundaries as '|'
                       -> train a CHARACTER n-gram (order 6 recommended)
  lm_corpus_word.txt   plain lines
                       -> train a WORD n-gram

Start with the character model. 100k lines is thin for a word n-gram over a
morphologically rich language like Sinhala, where the out-of-vocabulary rate on
unseen handwriting will be high; a character model degrades gracefully where a
word model simply misses.

Lines are restricted to the frozen charset, so the LM cannot propose a character
the CTC head is incapable of emitting.

Then, with kenlm installed:

    lmplz -o 6 --discount_fallback < lm_corpus_char.txt > sinhala_char_6gram.arpa
    build_binary sinhala_char_6gram.arpa sinhala_char_6gram.bin

and pass the .bin to `sinlens.decode.build_beam_decoder`.
"""

import argparse
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sinlens import charset as cs  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), '..')
SOURCES = ['data/train/printed_labels.csv', 'data/test/printed_labels.csv']
OUT_DIR = os.path.join(REPO, 'output')

WORD_BOUNDARY = '|'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--include-handwritten', action='store_true',
                    help='also include handwritten TRAIN labels (never test — '
                         'that would leak the evaluation text into the LM)')
    args = ap.parse_args()

    charset = cs.load()
    sources = list(SOURCES)
    if args.include_handwritten:
        sources.append('data/train/hw_labels.csv')

    texts, skipped = [], 0
    for rel in sources:
        path = os.path.join(REPO, rel)
        if not os.path.exists(path):
            print(f'skipping missing {rel}')
            continue
        with open(path, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                text = ' '.join(str(row['text']).split())
                if not text:
                    continue
                if not charset.covers(text):
                    skipped += 1
                    continue
                texts.append(text)
        print(f'{rel}: running total {len(texts)}')

    if not texts:
        sys.exit('no usable lines found')

    os.makedirs(OUT_DIR, exist_ok=True)
    word_path = os.path.join(OUT_DIR, 'lm_corpus_word.txt')
    char_path = os.path.join(OUT_DIR, 'lm_corpus_char.txt')

    with open(word_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(texts) + '\n')

    with open(char_path, 'w', encoding='utf-8') as f:
        for text in texts:
            tokens = [WORD_BOUNDARY if ch == ' ' else ch for ch in text]
            f.write(' '.join(tokens) + '\n')

    words = Counter(w for t in texts for w in t.split())
    chars = Counter(''.join(texts))
    print(f'\nlines kept      {len(texts)}  (skipped {skipped} out-of-charset)')
    print(f'running words   {sum(words.values())}  unique {len(words)}')
    print(f'characters      {sum(chars.values())}  unique {len(chars)}')
    print(f'hapax words     {sum(1 for c in words.values() if c == 1)} '
          f'({sum(1 for c in words.values() if c == 1) / len(words) * 100:.0f}% of vocab)'
          '  <- why the character model comes first')
    print(f'\nwrote {word_path}\n      {char_path}')
    print('\nnext:  lmplz -o 6 --discount_fallback < output/lm_corpus_char.txt '
          '> output/sinhala_char_6gram.arpa')


if __name__ == '__main__':
    main()

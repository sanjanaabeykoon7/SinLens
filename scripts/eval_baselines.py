"""SinLens against the OCR libraries that already read Sinhala.

The supervisor's question is "how does this compare to what already exists?",
and the only honest way to answer it is to run the alternative over the *same*
pages, through the *same* preprocessing, and score it with the *same* code.
That is all this script does.

Who the alternatives actually are, and why the list is short:

  * **Stock Tesseract `sin`** -- Google's Sinhala LSTM, shipped in
    `tessdata/sin.traineddata`. This is the real baseline: `sin_sinlens_v5` was
    fine-tuned *from* it, so the comparison measures exactly what 30,000 lines
    of training bought. It is also the only off-the-shelf engine on this
    machine that recognises Sinhala at all.
  * **EasyOCR** -- installed here, and it does **not** support Sinhala. The
    script probes its language list rather than asserting it, so the claim is
    checked on the machine that makes it.
  * **Everything else has no Sinhala model to run.** PaddleOCR and docTR
    publish none. Nor do the cloud APIs, with one partial exception: Google
    Cloud Vision lists Sinhala as *experimental* for printed text and does not
    list it as a handwriting script; Azure's Read model omits Sinhala from both
    its printed and handwritten lists; Amazon Textract detects six Latin-script
    languages and handwriting in English only. Those are facts about what the
    engines support, read off each vendor's own language list (see
    `OTHER_ENGINES` for the URLs), **not** a note that they went unevaluated --
    "not evaluated" is not a finding and does not belong in a results table.

**Only the baseline is run here.** The SinLens figures are read straight out of
`output/eval_printed_page_pipeline.json` and `output/eval_page_pipeline.json`
-- they are the canonical, already-published numbers, and re-measuring them
would produce a second slightly different figure to explain away for no gain.
This script therefore builds the same pages, runs the *other* engine over them,
and reports the pair.

That only holds if the pages really are the same ones, so the page assembly is
imported from those two scripts rather than re-implemented, the seed and the
shuffle are matched, and `check_config` refuses to write a comparison if the
recorded run used a different page count, line count or seed. The shuffle
matters more than it looks: `eval_printed_page_pipeline.py` shuffles the test
pool before slicing, and skipping that step silently selects a different 1,000
lines and moves the printed figure by half a point.

Both domains are scored **page level**, because that is what the app serves and
what both recorded figures are quoted at.

Usage:
    python scripts/eval_baselines.py                      # 100 printed, 12 handwritten
    python scripts/eval_baselines.py --printed-pages 12   # quick pass
    python scripts/eval_baselines.py --json output/eval_baselines.json
"""

import argparse
import importlib.util
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sinlens import decode                      # noqa: E402
from sinlens import segment as seg              # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# The canonical SinLens results. Read, never recomputed -- see the module note.
PRINTED_RESULTS = os.path.join(REPO, 'output/eval_printed_page_pipeline.json')
HW_RESULTS = os.path.join(REPO, 'output/eval_page_pipeline.json')

# Stock Google Sinhala. `sin_sinlens_v5` was fine-tuned from this exact file,
# which is why it is the baseline worth reporting rather than an arbitrary one.
STOCK_LANG = 'sin'

# The engines that cannot be benchmarked, each with the reason stated as a fact
# rather than as a status. "Not evaluated" is not a finding and does not belong
# in a results table; "this engine has no Sinhala model" is, and it is the
# actual argument for the project. Every claim below was read off the vendor's
# own language list on 2026-08-27 -- checked, not recalled -- and the URL is
# kept beside it so the next person can re-check it rather than trust it.
OTHER_ENGINES = {
    'paddleocr': {
        'sinhala': 'none',
        'detail': 'no Sinhala recognition model published; not installed here',
    },
    'doctr': {
        'sinhala': 'none',
        'detail': 'no Sinhala recognition model published; not installed here',
    },
    'google_cloud_vision': {
        'sinhala': 'printed only, experimental tier',
        'detail': ('listed as si / Sinh under Experimental languages for text '
                   'detection; absent from the supported handwriting scripts'),
        'offline': False,
        'source': 'https://docs.cloud.google.com/vision/docs/languages',
        'checked': '2026-08-27',
    },
    'azure_ai_vision_read': {
        'sinhala': 'none',
        'detail': ('absent from both the printed and the handwritten language '
                   'lists; handwriting is en, zh-Hans, fr, de, it, ja, ko, pt, es'),
        'offline': False,
        'source': ('https://learn.microsoft.com/en-us/azure/ai-services/'
                   'computer-vision/language-support'),
        'checked': '2026-08-27',
    },
    'amazon_textract': {
        'sinhala': 'none',
        'detail': ('detects English, French, German, Italian, Portuguese and '
                   'Spanish only; handwriting English only'),
        'offline': False,
        'source': 'https://docs.aws.amazon.com/textract/latest/dg/limits-document.html',
        'checked': '2026-08-27',
    },
}


def load_script(name):
    """Import a sibling script by path -- `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(REPO, 'scripts', name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_recorded(path):
    if not os.path.exists(path):
        raise SystemExit(
            f'{os.path.basename(path)} is missing. The SinLens side of this '
            f'comparison is read from it, not recomputed -- regenerate it first.')
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def check_config(recorded, pages, lines_per_page, seed, what):
    """Refuse to compare against a recorded run that used different pages.

    The whole claim is "same pages, different engine". If the recorded run was
    12 pages and this one is 100, that claim is false and the two CERs are not
    comparable -- so fail loudly instead of writing a plausible-looking table.
    """
    cfg = recorded.get('config', {})
    want = {'pages': pages, 'lines_per_page': lines_per_page, 'seed': seed}
    got = {k: cfg.get(k) for k in want}
    if got != want:
        raise SystemExit(
            f'{what}: recorded run used {got}, this run would use {want}. '
            f'The engines would be reading different pages.')


def easyocr_supports_sinhala():
    """Ask EasyOCR itself, on this machine, instead of quoting its README."""
    try:
        import easyocr
        from easyocr import config
    except Exception as exc:                     # not installed, or import broke
        return {'available': False, 'reason': str(exc)[:200]}
    langs = list(getattr(config, 'all_lang_list', []) or [])
    return {
        'available': True,
        'version': getattr(easyocr, '__version__', 'unknown'),
        'languages_supported': len(langs),
        'sinhala_supported': 'si' in langs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--printed-pages', type=int, default=100)
    ap.add_argument('--handwritten-pages', type=int, default=12)
    ap.add_argument('--lines-per-page', type=int, default=10)
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--json', default='output/eval_baselines.json')
    args = ap.parse_args()

    import pytesseract

    printed_eval = load_script('eval_printed_page_pipeline')
    hw_eval = load_script('eval_page_pipeline')
    serving = printed_eval.load_serving_code()   # app/app.py, by path

    def stock_ocr(pil_img):
        """Stock Sinhala, given every advantage our own model gets.

        Same preprocessing, same PSM, same empty-result retry. The only thing
        that differs between this and `serving.run_ocr` is `lang`.
        """
        config = f'--tessdata-dir {serving.TESSDATA_DIR} --psm 6 --oem 1'
        return pytesseract.image_to_string(
            pil_img, lang=STOCK_LANG, config=config).strip()

    results = {
        'script': os.path.basename(__file__),
        'protocol': ('page level, both domains: pages assembled from held-out '
                     'test lines and read whole, identical images given to '
                     'every engine'),
        'baseline': {
            'name': 'Tesseract 5 stock Sinhala (sin.traineddata)',
            'note': 'sin_sinlens_v5 was fine-tuned from this model',
            'psm': 6,
            'preprocessing': "app.py's own preprocess_image, same as SinLens",
        },
        'easyocr': easyocr_supports_sinhala(),
        'other_engines': OTHER_ENGINES,
    }

    def pair(ours_cer, theirs_cer, ours_key, ours_label):
        """One domain's row: our recorded figure beside the measured baseline."""
        return {
            'engines': {
                ours_key: {
                    'label': ours_label,
                    'cer_percent': round(ours_cer * 100, 4),
                    'char_accuracy_percent': round((1 - ours_cer) * 100, 4),
                    'source': 'recorded, not recomputed',
                },
                'tesseract_stock_sin': {
                    'label': 'Tesseract stock Sinhala',
                    'cer_percent': round(theirs_cer * 100, 4),
                    'char_accuracy_percent': round((1 - theirs_cer) * 100, 4),
                    'source': 'measured by this script',
                },
            },
            'improvement_points': round((theirs_cer - ours_cer) * 100, 4),
            'error_reduction_percent': round(
                (theirs_cer - ours_cer) / theirs_cer * 100, 2) if theirs_cer else None,
        }

    # ---------------- printed: recorded SinLens v5 vs measured stock sin -----
    printed_recorded = load_recorded(PRINTED_RESULTS)
    check_config(printed_recorded, args.printed_pages, args.lines_per_page,
                 args.seed, 'printed')
    ours_cer = printed_recorded['page_level']['cer_percent'] / 100.0

    lines = printed_eval.load_test_lines()
    rng = random.Random(args.seed)
    rng.shuffle(lines)                 # exactly as the recorded run selected
    need = args.printed_pages * args.lines_per_page
    if len(lines) < need:
        raise SystemExit(f'need {need} printed test lines, found {len(lines)}')
    chosen = lines[:need]

    stock_pred, refs = [], []
    t0 = time.time()
    for p in range(args.printed_pages):
        batch = chosen[p * args.lines_per_page:(p + 1) * args.lines_per_page]
        image, texts, _ = printed_eval.build_page(batch, rng, skew=0.0)
        processed = serving.preprocess_image(image)
        stock_pred.append((stock_ocr(processed) or stock_ocr(image)).strip())
        refs.append('\n'.join(texts))
        print('printed page %3d/%d' % (p + 1, args.printed_pages), end='\r')

    theirs_cer = decode.cer(stock_pred, refs)

    # The reference characters must match the recorded run's, or the two CERs
    # have different denominators and the comparison is not one.
    ref_chars = sum(len(r) for r in refs)
    recorded_chars = printed_recorded['totals']['page_reference_characters']
    if ref_chars != recorded_chars:
        raise SystemExit(
            f'printed: this run assembled {ref_chars} reference characters, the '
            f'recorded run used {recorded_chars}. Not the same pages.')

    results['printed'] = {
        'pages': args.printed_pages,
        'lines': len(chosen),
        'reference_characters': ref_chars,
        'seconds': round(time.time() - t0, 1),
        **pair(ours_cer, theirs_cer, 'sinlens_v5', 'SinLens (fine-tuned)'),
    }
    print('\nprinted : SinLens %.2f%% CER (recorded)   stock %.2f%% CER'
          % (ours_cer * 100, theirs_cer * 100))

    # ---------------- handwritten: recorded CRNN vs measured stock sin ------
    # Same construction as eval_page_pipeline -- shuffled pool, alternating
    # skew -- so the baseline reads the pages the recorded 23.35% was scored on.
    hw_recorded = load_recorded(HW_RESULTS)
    check_config(hw_recorded, args.handwritten_pages, args.lines_per_page,
                 args.seed, 'handwritten')
    hw_ours_cer = hw_recorded['cer_percent']['full_page_pipeline'] / 100.0

    pool = hw_eval.load_test_lines()
    rng = random.Random(args.seed)
    rng.shuffle(pool)

    hw_theirs, hw_refs = [], []
    t0 = time.time()
    for p in range(args.handwritten_pages):
        chunk = pool[p * args.lines_per_page:(p + 1) * args.lines_per_page]
        if len(chunk) < args.lines_per_page:
            break
        skew = hw_recorded['config']['skew_deg'] * (1 if p % 2 == 0 else -1)
        flat_img, texts, _ = hw_eval.build_page(chunk, rng, skew=0.0)
        skewed_img = seg.rotate(flat_img, -skew)

        processed = serving.preprocess_image(skewed_img)
        hw_theirs.append((stock_ocr(processed) or stock_ocr(skewed_img)).strip())
        hw_refs.append('\n'.join(texts))
        print('handwritten page %2d/%d' % (p + 1, args.handwritten_pages), end='\r')

    hw_theirs_cer = decode.cer(hw_theirs, hw_refs)
    results['handwritten'] = {
        'pages': len(hw_refs),
        'lines': len(hw_refs) * args.lines_per_page,
        'reference_characters': sum(len(r) for r in hw_refs),
        'seconds': round(time.time() - t0, 1),
        **pair(hw_ours_cer, hw_theirs_cer, 'sinlens_crnn', 'SinLens (trained CRNN)'),
    }
    print('\nhandwritten : SinLens %.2f%% CER (recorded)   stock %.2f%% CER'
          % (hw_ours_cer * 100, hw_theirs_cer * 100))

    if args.json:
        path = args.json if os.path.isabs(args.json) else os.path.join(REPO, args.json)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print('results written to %s' % path)


if __name__ == '__main__':
    main()

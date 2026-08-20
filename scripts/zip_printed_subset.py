"""Zip only the printed images named in the manifest, ready to upload to Drive.

The full printed corpus is 90,000 images but stage 1 only uses the 32,000 in
`output/printed_subset_manifest.csv`, so this packs just those.

Archive layout matches what pretrain_crnn_printed.ipynb expects:

    printed-lines.zip
      images/
        <file_name>.png ...

so that `unzip -d /content/printed/` produces `/content/printed/images/`.

Stored, not deflated: PNGs are already compressed, so deflating them costs
minutes of CPU for a percent or two of size.
"""

import csv
import os
import sys
import zipfile

REPO = os.path.join(os.path.dirname(__file__), '..')
MANIFEST = os.path.join(REPO, 'output/printed_subset_manifest.csv')
IMAGES = os.path.join(REPO, 'data/train/printed')
OUT_ZIP = os.path.join(REPO, 'output/printed-lines.zip')


def main():
    if not os.path.exists(MANIFEST):
        sys.exit(f'missing {MANIFEST} — run scripts/build_printed_subset.py first')

    with open(MANIFEST, encoding='utf-8') as f:
        names = [r['file_name'] for r in csv.DictReader(f)]
    print(f'manifest lists {len(names)} images')

    missing = []
    with zipfile.ZipFile(OUT_ZIP, 'w', zipfile.ZIP_STORED) as z:
        for i, name in enumerate(names, 1):
            src = os.path.join(IMAGES, name + '.png')
            if not os.path.exists(src):
                missing.append(name)
                continue
            z.write(src, arcname=f'images/{name}.png')
            if i % 5000 == 0:
                print(f'  {i}/{len(names)}')

    if missing:
        sys.exit(f'\n{len(missing)} images in the manifest are missing from '
                 f'{IMAGES}, e.g. {missing[:3]}. The zip is incomplete.')

    size_mb = os.path.getsize(OUT_ZIP) / 1024 / 1024
    with zipfile.ZipFile(OUT_ZIP) as z:
        packed = len(z.namelist())

    print(f'\npacked {packed} images, {size_mb:.0f} MB')
    print(f'\n{os.path.abspath(OUT_ZIP)}')
    print('\nUpload to Google Drive as:  MyDrive/SinLens/printed-lines.zip')


if __name__ == '__main__':
    main()

"""Build the unified train/val/test manifest from the raw dataset directories.

Unlike a copy-based split, this writes a manifest that points at the raw files
in place -- no duplication of the image data, and re-splitting with a different
seed costs nothing.

    python scripts/prepare_data.py
    python scripts/prepare_data.py --emds7 data/raw/EMDS7-crops --dibas data/raw/DIBaS

EMDS-7 is consumed as the per-object crops written by scripts/ingest_emds7.py,
not as the raw frames: the raw dataset is annotated for detection, and about
half its images carry more than one labelled organism, so a single label per
frame would be wrong for roughly half the data. Run that script first.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.manifest import build_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emds7', default='data/raw/EMDS7-crops',
                        help='EMDS-7 crops from scripts/ingest_emds7.py, '
                             'one folder per class')
    parser.add_argument('--dibas', default='data/raw/DIBaS',
                        help='DiBaS root containing one folder per species')
    parser.add_argument('--manifest', default='data/manifest.csv')
    parser.add_argument('--classes', default='data/classes.json')
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-per-class', type=int, default=20,
                        help='drop classes with fewer images than this; '
                             'EMDS-7 has classes holding a single crop, which '
                             'cannot be split or evaluated. 0 keeps all.')
    args = parser.parse_args()

    build_manifest(
        sources={'emds7': args.emds7, 'dibas': args.dibas},
        out_manifest=args.manifest,
        out_classes=args.classes,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_per_class=args.min_per_class,
    )


if __name__ == '__main__':
    main()

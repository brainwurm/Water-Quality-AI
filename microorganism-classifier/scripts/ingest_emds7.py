"""Turn EMDS-7 detection annotations into single-organism classification crops.

EMDS-7 is an object detection dataset: 2365 images carrying 13216 boxed
objects, and roughly half its images hold more than one labelled organism.
Feeding whole frames to a classifier would teach it multi-organism scenes under
a single label, so each box becomes its own sample instead.

Two filters matter:

* Boxes named ``unknown`` are dropped. They mark "an organism is here but we
  are not saying which", which is not a class -- training on them would teach
  the model that a real organism belongs to a bucket that means nothing.
* Tiny boxes are dropped. Below a few dozen pixels there is no morphology left
  to learn once the crop is resized to 224, only upscaling artifacts.

Labels stay as the dataset's own group codes (G001..G041). The published
species names are not distributed with the data, and guessing them in a tool
that speaks to drinking-water safety is not a defensible shortcut -- names can
be attached later at the knowledge-base layer without retraining.

    python scripts/ingest_emds7.py
    python scripts/ingest_emds7.py --context 0.15 --min-box 48
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config import ensure_dir

# Boxes carrying this label mark an unidentified organism, not a class.
UNKNOWN_LABEL = 'unknown'


def parse_annotation(xml_path):
    """Yield ``(label, (xmin, ymin, xmax, ymax))`` for each labelled object."""
    root = ET.parse(xml_path).getroot()
    for obj in root.findall('object'):
        label = (obj.findtext('name') or '').strip()
        box = obj.find('bndbox')
        if not label or box is None:
            continue
        try:
            coords = tuple(
                int(float(box.findtext(edge)))
                for edge in ('xmin', 'ymin', 'xmax', 'ymax')
            )
        except (TypeError, ValueError):
            continue
        yield label, coords


def expand(box, width, height, context):
    """Grow a box by a fraction of its size, clipped to the image.

    A box drawn tight to the organism cuts off the boundary -- flagella, cilia,
    the edge of a shell -- which is often exactly what separates two species.
    A small margin keeps that context without pulling in a neighbour.
    """
    xmin, ymin, xmax, ymax = box
    pad_x = (xmax - xmin) * context
    pad_y = (ymax - ymin) * context
    return (
        max(0, int(xmin - pad_x)),
        max(0, int(ymin - pad_y)),
        min(width, int(xmax + pad_x)),
        min(height, int(ymax + pad_y)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', default='data/raw/EMDS7/EMDS7')
    parser.add_argument('--annotations', default='data/raw/EMDS7/EMDS7xml')
    parser.add_argument('--out', default='data/raw/EMDS7-crops',
                        help='written as <out>/<label>/<crop>.png')
    parser.add_argument('--context', type=float, default=0.12,
                        help='fraction of box size added as margin')
    parser.add_argument('--min-box', type=int, default=32,
                        help='drop boxes whose shorter side is under this')
    parser.add_argument('--keep-unknown', action='store_true',
                        help='keep boxes labelled "unknown" (not recommended)')
    args = parser.parse_args()

    if not os.path.isdir(args.images):
        raise SystemExit(f'no EMDS-7 images at {args.images}')

    ensure_dir(args.out)

    xml_files = sorted(
        f for f in os.listdir(args.annotations) if f.endswith('.xml'))
    if not xml_files:
        raise SystemExit(f'no XML annotations in {args.annotations}')

    per_class = Counter()
    stats = Counter()

    for xml_name in xml_files:
        stem = os.path.splitext(xml_name)[0]
        image_path = os.path.join(args.images, f'{stem}.png')
        if not os.path.exists(image_path):
            stats['missing_image'] += 1
            continue

        try:
            image = Image.open(image_path).convert('RGB')
        except OSError:
            stats['unreadable'] += 1
            continue

        width, height = image.size

        for index, (label, box) in enumerate(
                parse_annotation(os.path.join(args.annotations, xml_name))):
            stats['objects'] += 1

            if label == UNKNOWN_LABEL and not args.keep_unknown:
                stats['dropped_unknown'] += 1
                continue

            xmin, ymin, xmax, ymax = expand(box, width, height, args.context)
            if xmax - xmin < args.min_box or ymax - ymin < args.min_box:
                stats['dropped_small'] += 1
                continue

            class_dir = ensure_dir(os.path.join(args.out, label))
            crop = image.crop((xmin, ymin, xmax, ymax))
            crop.save(os.path.join(class_dir, f'{stem}-{index:02d}.png'))

            per_class[label] += 1
            stats['written'] += 1

    print(f'images        {len(xml_files)}')
    print(f'objects       {stats["objects"]}')
    print(f'  unknown     {stats["dropped_unknown"]} dropped')
    print(f'  too small   {stats["dropped_small"]} dropped (<{args.min_box}px)')
    if stats['missing_image']:
        print(f'  no image    {stats["missing_image"]} annotations skipped')
    if stats['unreadable']:
        print(f'  unreadable  {stats["unreadable"]} images skipped')
    print(f'crops written {stats["written"]} across {len(per_class)} classes')

    if per_class:
        ordered = per_class.most_common()
        print(f'\nlargest  {ordered[0][0]}: {ordered[0][1]}')
        print(f'smallest {ordered[-1][0]}: {ordered[-1][1]}')
        thin = [f'{name} ({count})' for name, count in ordered if count < 10]
        if thin:
            # Surfaced because a class this thin cannot support a val and test
            # split, and its reported per-class F1 will be noise.
            print(f'\n{len(thin)} classes under 10 crops: {", ".join(thin)}')

    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()

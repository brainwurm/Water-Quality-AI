"""Generate a stand-in dataset so the full pipeline runs before the real data lands.

EMDS-7 and DiBaS both require manual download (see data/README.md). This script
produces procedurally drawn images with the same class names and directory
layout, so training, quantization, the server, and the UI can all be built and
verified end to end today. Swapping in the real datasets is a path change.

These images are crude geometric renderings, not simulated microscopy. They
exist to exercise the pipeline. Accuracy numbers from them mean nothing about
real-world performance.

    python scripts/make_synthetic.py --per-class 24
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SHAPES = ['coccus', 'rod', 'chain', 'branched', 'spiral', 'ciliate', 'flagellate']


def class_signature(class_name):
    """Derive a deterministic visual identity for a class from its name.

    Each class must be visually separable, otherwise the smoke test cannot tell
    a working training loop from a broken one.
    """
    digest = hashlib.sha256(class_name.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], 'big'))

    hue_base = rng.randint(0, 255)
    return {
        'shape': SHAPES[digest[8] % len(SHAPES)],
        'fg': (
            (hue_base + rng.randint(-20, 20)) % 256,
            (hue_base * 3 + 60) % 256,
            (hue_base * 7 + 120) % 256,
        ),
        'bg': (
            200 + digest[9] % 40,
            200 + digest[10] % 40,
            200 + digest[11] % 40,
        ),
        'size': 8 + digest[12] % 22,
        'count': 4 + digest[13] % 14,
        'elongation': 1.0 + (digest[14] % 40) / 10.0,
    }


def draw_organism(draw, sig, cx, cy, scale, angle, colour):
    shape = sig['shape']
    r = sig['size'] * scale
    long_r = r * sig['elongation']
    dx, dy = math.cos(angle), math.sin(angle)

    if shape == 'coccus':
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour)
    elif shape == 'rod':
        draw.line([cx - long_r * dx, cy - long_r * dy,
                   cx + long_r * dx, cy + long_r * dy],
                  fill=colour, width=max(2, int(r)))
    elif shape == 'chain':
        for i in range(-2, 3):
            ox, oy = cx + dx * i * r * 1.7, cy + dy * i * r * 1.7
            draw.ellipse([ox - r, oy - r, ox + r, oy + r], fill=colour)
    elif shape == 'branched':
        for k in range(3):
            a = angle + k * 2.09
            draw.line([cx, cy, cx + math.cos(a) * long_r, cy + math.sin(a) * long_r],
                      fill=colour, width=max(2, int(r * 0.5)))
    elif shape == 'spiral':
        pts = []
        for step in range(14):
            t = step / 3.0
            rr = r * 0.45 * t
            pts.append((cx + math.cos(t + angle) * rr, cy + math.sin(t + angle) * rr))
        draw.line(pts, fill=colour, width=max(2, int(r * 0.35)))
    elif shape == 'ciliate':
        draw.ellipse([cx - long_r, cy - r, cx + long_r, cy + r], fill=colour)
        for k in range(12):
            a = k * math.pi / 6
            draw.line([cx + math.cos(a) * long_r * 0.9, cy + math.sin(a) * r * 0.9,
                       cx + math.cos(a) * long_r * 1.4, cy + math.sin(a) * r * 1.4],
                      fill=colour, width=1)
    else:  # flagellate
        draw.ellipse([cx - r * 0.7, cy - long_r, cx + r * 0.7, cy + long_r], fill=colour)
        draw.line([cx, cy - long_r, cx + dx * r * 3, cy - long_r - abs(dy) * r * 3],
                  fill=colour, width=1)


def render(class_name, index, size=256):
    sig = class_signature(class_name)
    rng = random.Random(hash((class_name, index)) & 0xFFFFFFFF)

    img = Image.new('RGB', (size, size), sig['bg'])
    draw = ImageDraw.Draw(img)

    # Uneven illumination, as in a real microscope field.
    for _ in range(3):
        cx, cy = rng.randint(0, size), rng.randint(0, size)
        r = rng.randint(size // 3, size)
        tint = tuple(min(255, c + rng.randint(5, 18)) for c in sig['bg'])
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tint)

    n = max(1, sig['count'] + rng.randint(-2, 2))
    for _ in range(n):
        colour = tuple(
            max(0, min(255, c + rng.randint(-25, 25))) for c in sig['fg']
        )
        draw_organism(
            draw, sig,
            cx=rng.randint(0, size), cy=rng.randint(0, size),
            scale=rng.uniform(0.75, 1.3),
            angle=rng.uniform(0, math.tau),
            colour=colour,
        )

    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.4)))

    # Sensor noise, so the model cannot key on perfectly flat regions.
    px = img.load()
    for _ in range(size * 12):
        x, y = rng.randint(0, size - 1), rng.randint(0, size - 1)
        r, g, b = px[x, y]
        d = rng.randint(-18, 18)
        px[x, y] = (max(0, min(255, r + d)),
                    max(0, min(255, g + d)),
                    max(0, min(255, b + d)))

    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--knowledge', default='knowledge/taxa.json',
                        help='class names are taken from the knowledge base so '
                             'the two can never drift apart')
    parser.add_argument('--out', default='data/raw')
    parser.add_argument('--per-class', type=int, default=24)
    parser.add_argument('--size', type=int, default=256)
    args = parser.parse_args()

    with open(args.knowledge) as fh:
        taxa = json.load(fh)['taxa']

    source_dirs = {'emds7': 'EMDS-7', 'dibas': 'DIBaS'}
    total = 0

    for full_name, entry in sorted(taxa.items()):
        source, class_name = full_name.split('/', 1)
        out_dir = os.path.join(args.out, source_dirs[entry['source']], class_name)
        os.makedirs(out_dir, exist_ok=True)

        for i in range(args.per_class):
            path = os.path.join(out_dir, f'{class_name}_{i:03d}.png')
            render(full_name, i, args.size).save(path)
            total += 1

        print(f'{full_name}: {args.per_class} images')

    print(f'\n{total} synthetic images across {len(taxa)} classes in {args.out}')
    print('These are placeholders. Replace with real EMDS-7 / DiBaS before '
          'reporting any results.')


if __name__ == '__main__':
    main()

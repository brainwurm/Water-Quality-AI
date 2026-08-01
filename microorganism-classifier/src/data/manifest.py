"""Build a unified label space across EMDS-7 and DiBaS.

The two datasets have disjoint label sets and different image domains, so class
names are namespaced by source (``emds7/Actinophrys``, ``dibas/Escherichia.coli``)
to guarantee no collision. The class list is derived from what is actually on
disk -- never hardcoded -- so adding or dropping a source does not require a
code change.
"""

import csv
import json
import os
import random
from collections import Counter, defaultdict

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')

# EMDS-7 ships ground-truth segmentation masks beside the images. This is a
# classification task, so mask directories are skipped on ingest.
SKIP_DIR_TOKENS = ('mask', 'gt', 'label', 'annotation', 'groundtruth')


def _is_image(name):
    return name.lower().endswith(IMAGE_EXTS) and not name.startswith('.')


def _is_usable(path):
    """Reject empty files.

    A zero-byte image survives an interrupted or disk-full extraction, and an
    iCloud-evicted file looks the same. Either way it passes an extension check
    and then raises deep inside a DataLoader worker mid-epoch, which is an
    expensive place to discover it. Catching it at manifest time costs one stat
    per file.
    """
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


def _skip_dir(name):
    lowered = name.lower()
    return name.startswith('.') or any(tok in lowered for tok in SKIP_DIR_TOKENS)


def scan_source(root_dir, source_name):
    """Collect (image_path, class_name) pairs from one dataset root.

    Expects ``root_dir/<class_name>/<image>``. Images nested deeper inside a
    class folder are still picked up, which keeps ingest tolerant of the way
    these archives actually unpack.
    """
    if not os.path.isdir(root_dir):
        return []

    samples = []
    skipped = []
    for class_name in sorted(os.listdir(root_dir)):
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_dir) or _skip_dir(class_name):
            continue

        for current, subdirs, files in os.walk(class_dir):
            subdirs[:] = [d for d in subdirs if not _skip_dir(d)]
            for fname in sorted(files):
                if not _is_image(fname):
                    continue
                path = os.path.join(current, fname)
                if not _is_usable(path):
                    skipped.append(path)
                    continue
                samples.append((path, f'{source_name}/{class_name}'))

    if skipped:
        print(f'  {len(skipped)} empty/unreadable files skipped in {root_dir}:')
        for path in skipped[:5]:
            print(f'    {path}')
        if len(skipped) > 5:
            print(f'    ... and {len(skipped) - 5} more')

    return samples


def stratified_split(samples, train_ratio, val_ratio, seed):
    """Split per class so no class can vanish from a split.

    DiBaS has roughly 20 images per species; a global random split will empty
    some species out of val entirely, which silently corrupts both the
    model-selection metric and the quantization calibration set.
    """
    by_class = defaultdict(list)
    for path, class_name in samples:
        by_class[class_name].append(path)

    rng = random.Random(seed)
    assignments = []

    for class_name in sorted(by_class):
        paths = sorted(by_class[class_name])
        rng.shuffle(paths)
        n = len(paths)

        # Guarantee at least one image in val and test whenever the class has
        # enough to spare, rather than letting rounding drop them.
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n:
            n_train = max(1, n - 2) if n >= 3 else n
            n_val = 1 if n >= 3 else 0
        n_test = n - n_train - n_val

        for i, path in enumerate(paths):
            if i < n_train:
                split = 'train'
            elif i < n_train + n_val:
                split = 'val'
            else:
                split = 'test'
            assignments.append((path, class_name, split))

        if n_test <= 0:
            print(f'  warning: class {class_name} has only {n} images, no test split')

    return assignments


def drop_thin_classes(samples, min_per_class):
    """Remove classes with too few images to train or evaluate.

    EMDS-7 is severely long-tailed -- its largest class holds a few hundred
    crops and several hold one. A class with a single image cannot be split
    across train, val, and test, so it contributes nothing measurable while
    still occupying an output logit and diluting the loss.

    Dropping is done here rather than by deleting crops on disk, so the cut is
    reversible and the threshold stays visible in the pipeline.
    """
    if not min_per_class or min_per_class <= 1:
        return samples, {}

    counts = Counter(class_name for _, class_name in samples)
    dropped = {name: n for name, n in counts.items() if n < min_per_class}
    if dropped:
        print(f'\ndropping {len(dropped)} classes under {min_per_class} images '
              f'({sum(dropped.values())} images):')
        for name, n in sorted(dropped.items(), key=lambda kv: -kv[1]):
            print(f'  {name:<28}{n}')

    return [s for s in samples if s[1] not in dropped], dropped


def build_manifest(sources, out_manifest, out_classes,
                   train_ratio=0.7, val_ratio=0.15, seed=42,
                   min_per_class=0):
    """Write ``manifest.csv`` and ``classes.json`` from the given dataset roots.

    Args:
        sources: mapping of ``source_name -> root_dir``.
        out_manifest: CSV path (path, class_name, class_idx, source, split).
        out_classes: JSON path holding the ordered class list.
        min_per_class: drop classes with fewer images than this. 0 keeps all.
    """
    all_samples = []
    for source_name, root_dir in sorted(sources.items()):
        found = scan_source(root_dir, source_name)
        print(f'{source_name}: {len(found)} images from {root_dir}')
        if not found:
            print(f'  warning: nothing found under {root_dir} -- skipping source')
        all_samples.extend(found)

    if not all_samples:
        raise SystemExit(
            'No images found in any source. Check data/README.md for the '
            'expected layout, or run scripts/make_synthetic.py to generate '
            'stand-in data.'
        )

    all_samples, _ = drop_thin_classes(all_samples, min_per_class)
    if not all_samples:
        raise SystemExit(
            f'every class fell below --min-per-class {min_per_class}'
        )

    assignments = stratified_split(all_samples, train_ratio, val_ratio, seed)

    classes = sorted({class_name for _, class_name, _ in assignments})
    class_to_idx = {name: i for i, name in enumerate(classes)}

    os.makedirs(os.path.dirname(out_manifest) or '.', exist_ok=True)
    with open(out_manifest, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['path', 'class_name', 'class_idx', 'source', 'split'])
        for path, class_name, split in assignments:
            writer.writerow([
                path, class_name, class_to_idx[class_name],
                class_name.split('/', 1)[0], split,
            ])

    with open(out_classes, 'w') as fh:
        json.dump({'classes': classes, 'num_classes': len(classes)}, fh, indent=2)

    counts = defaultdict(int)
    for _, _, split in assignments:
        counts[split] += 1

    print(f'\n{len(classes)} classes, {len(assignments)} images')
    print(f"train {counts['train']}  val {counts['val']}  test {counts['test']}")
    print(f'wrote {out_manifest} and {out_classes}')

    return classes


def load_classes(path):
    with open(path) as fh:
        return json.load(fh)['classes']

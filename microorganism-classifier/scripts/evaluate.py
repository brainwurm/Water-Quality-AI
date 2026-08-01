"""Evaluate a trained checkpoint and write a report to outputs/.

    python scripts/evaluate.py
    python scripts/evaluate.py --split test --checkpoint checkpoints/hybrid/best_model.pth
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import MicroorganismDataset
from src.data.manifest import load_classes
from src.data.transforms import get_val_transforms
from src.evaluation.metrics import (
    compute_metrics, confusion, expected_calibration_error, full_report,
    per_class_f1, topk_accuracy,
)
from src.models.hybrid_model import build_model
from src.utils.config import ensure_dir, get_device, load_config


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    logits, labels = [], []
    for images, targets in tqdm(loader, desc='evaluating'):
        logits.append(model(images.to(device)).float().cpu())
        labels.append(targets)
    return torch.cat(logits), torch.cat(labels)


def plot_confusion(matrix, class_names, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Row-normalised: raw counts are unreadable when class sizes differ, and
    # the question being asked is "what does this class get confused with".
    with np.errstate(invalid='ignore', divide='ignore'):
        normed = matrix / matrix.sum(axis=1, keepdims=True)
    normed = np.nan_to_num(normed)

    size = max(8, len(class_names) * 0.22)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(normed, cmap='Greys', vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel('predicted')
    ax.set_ylabel('actual')
    ax.set_title('Confusion (row-normalised)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(probs, labels, path, n_bins=15):
    """Confidence against observed accuracy.

    Points below the diagonal are overconfidence, which is what turns a
    threshold-gated safety tier into a confident wrong answer.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    confidences = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)

    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum():
            xs.append(confidences[mask].mean())
            ys.append(correct[mask].mean())

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], '--', color='#b0b4b6', label='perfect calibration')
    ax.plot(xs, ys, 'o-', color='#16181a', label='model')
    ax.set_xlabel('confidence')
    ax.set_ylabel('accuracy')
    ax.set_title('Reliability')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--checkpoint', default='checkpoints/hybrid/best_model.pth')
    parser.add_argument('--split', default='test')
    parser.add_argument('--out-dir', default='outputs')
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device()
    classes = load_classes(config['data']['classes'])
    out_dir = ensure_dir(args.out_dir)

    dataset = MicroorganismDataset(
        config['data']['manifest'], classes,
        get_val_transforms(config['data']['img_size']), split=args.split)
    loader = DataLoader(dataset, batch_size=config['data']['batch_size'],
                        shuffle=False, num_workers=config['data']['num_workers'])

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(config, len(classes)).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    logits, labels = collect(model, loader, device)

    temperature = (ckpt.get('calibration') or {}).get('temperature', 1.0)
    probs = torch.softmax(logits / temperature, dim=1).numpy()
    y_true = labels.numpy()
    y_pred = probs.argmax(axis=1)

    metrics = compute_metrics(y_true, y_pred, len(classes))
    metrics['top3'] = topk_accuracy(probs, y_true, k=3)
    metrics['ece'] = expected_calibration_error(probs, y_true)
    metrics['temperature'] = temperature
    metrics['split'] = args.split
    metrics['n'] = len(dataset)

    print(f'\n{args.split}: {len(dataset)} images, {len(classes)} classes')
    for key in ('accuracy', 'macro_f1', 'weighted_f1', 'top3'):
        print(f'  {key:<12}{metrics[key]:.2f}%')
    print(f'  {"ECE":<12}{metrics["ece"]:.4f}')

    f1s = per_class_f1(y_true, y_pred, len(classes))
    order = np.argsort(f1s)
    print('\nweakest classes:')
    for i in order[:8]:
        print(f'  {classes[i]:<44}{f1s[i]:6.2f}%')

    # Per-source breakdown. EMDS-7 and DiBaS are different imaging domains, so
    # a single aggregate number can hide one of them performing badly.
    by_source = {}
    for source in sorted({c.split('/')[0] for c in classes}):
        idx = [i for i, c in enumerate(classes) if c.startswith(f'{source}/')]
        mask = np.isin(y_true, idx)
        if mask.sum():
            by_source[source] = {
                'n': int(mask.sum()),
                'accuracy': float((y_pred[mask] == y_true[mask]).mean() * 100),
            }
    print('\nby source:')
    for source, stats in by_source.items():
        print(f'  {source:<10}{stats["accuracy"]:6.2f}%  ({stats["n"]} images)')
    metrics['by_source'] = by_source

    report_path = os.path.join(out_dir, f'report_{args.split}.txt')
    with open(report_path, 'w') as fh:
        fh.write(full_report(y_true, y_pred, classes))

    with open(os.path.join(out_dir, f'metrics_{args.split}.json'), 'w') as fh:
        json.dump(metrics, fh, indent=2)

    plot_confusion(confusion(y_true, y_pred, len(classes)), classes,
                   os.path.join(out_dir, f'confusion_{args.split}.png'))
    plot_reliability(probs, y_true,
                     os.path.join(out_dir, f'reliability_{args.split}.png'))

    print(f'\nwrote report, metrics, confusion matrix, and reliability plot to {out_dir}/')


if __name__ == '__main__':
    main()

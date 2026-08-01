"""Refit confidence calibration on an existing checkpoint.

Separate from training because the abstain threshold is a deployment decision,
not a training one: it trades false abstains against false verdicts, and tuning
it should not cost a retrain.

    python scripts/calibrate.py
    python scripts/calibrate.py --energy-percentile 99.9
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import MicroorganismDataset
from src.data.manifest import load_classes
from src.data.transforms import get_val_transforms
from src.models.hybrid_model import build_model
from src.training.calibrate import calibrate
from src.utils.config import get_device, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--checkpoint', default='checkpoints/hybrid/best_model.pth')
    parser.add_argument('--split', default='val')
    parser.add_argument('--energy-percentile', type=float)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device()
    classes = load_classes(config['data']['classes'])

    percentile = (
        args.energy_percentile
        if args.energy_percentile is not None
        else config['inference'].get('energy_percentile', 99.5)
    )

    dataset = MicroorganismDataset(
        config['data']['manifest'], classes,
        get_val_transforms(config['data']['img_size']), split=args.split)
    loader = DataLoader(dataset, batch_size=config['data']['batch_size'],
                        shuffle=False, num_workers=config['data']['num_workers'])

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(config, len(classes)).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    print(f'Calibrating on {len(dataset)} {args.split} images')
    calibration = calibrate(model, loader, device, energy_percentile=percentile)

    ckpt['calibration'] = calibration
    torch.save(ckpt, args.checkpoint)

    out = os.path.join(os.path.dirname(args.checkpoint), 'calibration.json')
    with open(out, 'w') as fh:
        json.dump(calibration, fh, indent=2)

    print(f'\nUpdated {args.checkpoint}')
    print('Re-run scripts/quantize.py so the served metadata picks this up.')


if __name__ == '__main__':
    main()

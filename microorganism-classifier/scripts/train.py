"""Train the hybrid CNN-Transformer.

    python scripts/train.py
    python scripts/train.py --epochs 2 --batch-size 16
    python scripts/train.py --resume checkpoints/hybrid/last_model.pth
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import MicroorganismDataset
from src.data.manifest import load_classes
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.hybrid_model import build_model
from src.training.calibrate import calibrate
from src.training.trainer import Trainer
from src.utils.config import (
    count_parameters, ensure_dir, get_device, load_config, set_seed,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--device')
    parser.add_argument('--resume')
    parser.add_argument('--no-pretrained', action='store_true',
                        help='skip downloading ImageNet weights (offline runs)')
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs:
        config['train']['epochs'] = args.epochs
    if args.batch_size:
        config['data']['batch_size'] = args.batch_size
    if args.lr:
        config['train']['lr'] = args.lr
    if args.no_pretrained:
        config['model']['pretrained'] = False

    set_seed(config['train']['seed'])
    device = get_device(args.device)
    print(f'Device: {device}')

    classes = load_classes(config['data']['classes'])
    num_classes = len(classes)

    train_ds = MicroorganismDataset(
        config['data']['manifest'], classes,
        transform=get_train_transforms(config['data']['img_size'], config['augment']),
        split='train',
    )
    val_ds = MicroorganismDataset(
        config['data']['manifest'], classes,
        transform=get_val_transforms(config['data']['img_size']),
        split='val',
    )

    # A balanced sampler and shuffling are mutually exclusive; the sampler
    # already randomises order.
    sampler = train_ds.balanced_sampler() if config['data']['balanced_sampler'] else None
    train_loader = DataLoader(
        train_ds, batch_size=config['data']['batch_size'],
        sampler=sampler, shuffle=sampler is None,
        num_workers=config['data']['num_workers'],
        pin_memory=device.type == 'cuda', persistent_workers=config['data']['num_workers'] > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config['data']['batch_size'], shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=device.type == 'cuda', persistent_workers=config['data']['num_workers'] > 0,
    )

    print(f'{num_classes} classes  |  train {len(train_ds)}  val {len(val_ds)}')

    model = build_model(config, num_classes).to(device)
    total, trainable = count_parameters(model)
    print(f'Parameters: {total / 1e6:.2f}M total, {trainable / 1e6:.2f}M trainable')
    print(f'FP32 size:  {total * 4 / 1e6:.1f} MB  ->  INT8: ~{total / 1e6:.1f} MB')

    criterion = nn.CrossEntropyLoss(
        weight=train_ds.class_weights().to(device),
        label_smoothing=config['train']['label_smoothing'],
    )
    optimizer = optim.AdamW(model.param_groups(
        lr=config['train']['lr'],
        backbone_lr_mult=config['train']['backbone_lr_mult'],
        weight_decay=config['train']['weight_decay'],
    ))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['train']['epochs'])

    trainer = Trainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        criterion=criterion, optimizer=optimizer, device=device,
        scheduler=scheduler, checkpoint_dir=config['train']['checkpoint_dir'],
        num_classes=num_classes, class_names=classes,
        grad_clip=config['train']['grad_clip'], amp=config['train']['amp'],
        freeze_backbone_epochs=config['train']['freeze_backbone_epochs'],
        early_stop_patience=config['train']['early_stop_patience'],
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train(config['train']['epochs'])

    # Calibrate the best checkpoint, not the final one -- they differ whenever
    # early stopping or a mid-run peak selected an earlier epoch.
    ckpt_dir = ensure_dir(config['train']['checkpoint_dir'])
    best_path = os.path.join(ckpt_dir, 'best_model.pth')
    print('\nCalibrating confidence on the validation set')
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best['model_state_dict'])

    calibration = calibrate(
        model, val_loader, device,
        energy_percentile=config['inference'].get('energy_percentile', 99.5),
    )

    best['calibration'] = calibration
    best['config'] = config
    torch.save(best, best_path)

    with open(os.path.join(ckpt_dir, 'calibration.json'), 'w') as fh:
        json.dump(calibration, fh, indent=2)

    print(f'\nDone. Best macro-F1 {trainer.best_val_f1:.2f}%  ->  {best_path}')


if __name__ == '__main__':
    main()

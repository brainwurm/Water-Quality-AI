"""Export to ONNX, quantize to INT8, and benchmark the result.

    python scripts/quantize.py
    python scripts/quantize.py --checkpoint checkpoints/hybrid/best_model.pth
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import MicroorganismDataset
from src.data.manifest import load_classes
from src.data.transforms import get_val_transforms
from src.models.hybrid_model import build_model
from src.quantize import benchmark, export_onnx, ptq
from src.utils.config import ensure_dir, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--checkpoint', default='checkpoints/hybrid/best_model.pth')
    parser.add_argument('--out-dir', default='checkpoints/onnx')
    parser.add_argument('--calib-samples', type=int, default=300)
    parser.add_argument('--tolerance', type=float, default=1.5,
                        help='max acceptable macro-F1 drop, in points')
    parser.add_argument('--split', default='test',
                        help='split to benchmark on; calibration always uses train')
    args = parser.parse_args()

    config = load_config(args.config)
    classes = load_classes(config['data']['classes'])
    img_size = config['data']['img_size']
    out_dir = ensure_dir(args.out_dir)

    print(f'Loading {args.checkpoint}')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = build_model(config, len(classes))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    val_transform = get_val_transforms(img_size)
    # Calibration draws from train so the benchmark split stays untouched --
    # tuning quantization ranges on the data used to report accuracy would
    # inflate the result.
    calib_ds = MicroorganismDataset(
        config['data']['manifest'], classes, val_transform, split='train')
    eval_ds = MicroorganismDataset(
        config['data']['manifest'], classes, val_transform, split=args.split)

    fp32_path = os.path.join(out_dir, 'model_fp32.onnx')
    int8_path = os.path.join(out_dir, 'model_int8.onnx')

    print('\n--- ONNX export ---')
    export_onnx.export(model, fp32_path, img_size=img_size)

    print('\n--- INT8 quantization ---')
    ptq.quantize(fp32_path, int8_path, calib_ds, num_samples=args.calib_samples)

    print(f'\n--- benchmark on {args.split} ({len(eval_ds)} images) ---')
    results = benchmark.compare(
        fp32_path, int8_path, eval_ds, classes,
        img_size=img_size, tolerance=args.tolerance,
    )

    # The server needs the class list and calibration alongside the weights,
    # otherwise the ONNX file alone cannot be served correctly.
    metadata = {
        'classes': classes,
        'num_classes': len(classes),
        'img_size': img_size,
        'calibration': ckpt.get('calibration', {}),
        'knowledge_version': None,
        'benchmark': results,
    }
    with open(os.path.join(out_dir, 'model_meta.json'), 'w') as fh:
        json.dump(metadata, fh, indent=2)

    print(f'\nWrote {out_dir}/model_int8.onnx and model_meta.json')
    if not results['passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()

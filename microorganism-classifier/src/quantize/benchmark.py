"""Compare FP32 and INT8 on accuracy, size, and latency.

Quantization is only worth doing if the accuracy cost is small, and "small"
has to be measured rather than assumed -- particularly per class, since INT8
damage tends to concentrate in the classes that were already weakest.
"""

import os
import platform
import time

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import compute_metrics, per_class_f1, topk_accuracy


def _session(path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])


def evaluate_onnx(model_path, dataset, batch_size=16, num_classes=None):
    session = _session(model_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    logits, labels = [], []
    for images, targets in tqdm(loader, desc=os.path.basename(model_path)):
        out = session.run(None, {'input': images.numpy()})[0]
        logits.append(out)
        labels.append(targets.numpy())

    logits = np.concatenate(logits)
    labels = np.concatenate(labels)
    preds = logits.argmax(1)

    metrics = compute_metrics(labels, preds, num_classes or logits.shape[1])
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    metrics['top3'] = topk_accuracy(probs, labels, k=3)
    metrics['size_mb'] = os.path.getsize(model_path) / 1e6

    return metrics, logits, labels


def measure_latency(model_path, img_size=224, runs=50, warmup=10):
    session = _session(model_path)
    x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {'input': x})

    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {'input': x})
        timings.append((time.perf_counter() - start) * 1000)

    timings = np.array(timings)
    return {
        'p50_ms': float(np.percentile(timings, 50)),
        'p95_ms': float(np.percentile(timings, 95)),
        'mean_ms': float(timings.mean()),
    }


def compare(fp32_path, int8_path, dataset, class_names,
            img_size=224, batch_size=16, tolerance=1.5):
    num_classes = len(class_names)

    fp32_metrics, fp32_logits, labels = evaluate_onnx(
        fp32_path, dataset, batch_size, num_classes)
    int8_metrics, int8_logits, _ = evaluate_onnx(
        int8_path, dataset, batch_size, num_classes)

    fp32_latency = measure_latency(fp32_path, img_size)
    int8_latency = measure_latency(int8_path, img_size)

    delta_f1 = int8_metrics['macro_f1'] - fp32_metrics['macro_f1']

    print('\n' + '=' * 66)
    print('FP32 vs INT8')
    print('=' * 66)
    print(f'{"metric":<18}{"FP32":>14}{"INT8":>14}{"delta":>16}')
    print('-' * 66)
    for key, unit in [('accuracy', '%'), ('macro_f1', '%'),
                      ('top3', '%'), ('size_mb', ' MB')]:
        a, b = fp32_metrics[key], int8_metrics[key]
        print(f'{key:<18}{a:>13.2f}{unit}{b:>13.2f}{unit}{b - a:>+15.2f}{unit}')
    for key in ['p50_ms', 'p95_ms']:
        a, b = fp32_latency[key], int8_latency[key]
        print(f'{key:<18}{a:>13.2f}{"ms"}{b:>13.2f}{"ms"}{b - a:>+15.2f}{"ms"}')
    print('-' * 66)
    print(f'size reduction    {fp32_metrics["size_mb"] / int8_metrics["size_mb"]:.2f}x')
    print(f'speedup           {fp32_latency["p50_ms"] / int8_latency["p50_ms"]:.2f}x')

    # Latency here is CPU, not GPU: Apple silicon has no usable INT8 path, so
    # the quantized model is measured on the ONNX Runtime CPU provider. The
    # artifact is what a CUDA or TensorRT provider would consume, but these
    # particular numbers are not GPU numbers and should not be quoted as such.
    print(f'\nruntime           ONNX Runtime CPUExecutionProvider '
          f'({platform.processor() or platform.machine()})')
    print('                  INT8 latency is CPU-measured, not GPU-measured.')

    fp32_f1s = per_class_f1(labels, fp32_logits.argmax(1), num_classes)
    int8_f1s = per_class_f1(labels, int8_logits.argmax(1), num_classes)
    regressions = np.argsort(int8_f1s - fp32_f1s)[:5]

    print('\nclasses most damaged by quantization:')
    for i in regressions:
        drop = int8_f1s[i] - fp32_f1s[i]
        if drop < 0:
            print(f'  {class_names[i]:<40}{fp32_f1s[i]:6.1f}% -> '
                  f'{int8_f1s[i]:6.1f}%  ({drop:+.1f})')
    if all((int8_f1s - fp32_f1s)[i] >= 0 for i in regressions):
        print('  none')

    passed = delta_f1 >= -tolerance
    print('\n' + ('=' * 66))
    if passed:
        print(f'PASS  macro-F1 changed {delta_f1:+.2f}%, within the '
              f'{tolerance:.1f}% tolerance. Ship the INT8 model.')
    else:
        print(f'FAIL  macro-F1 dropped {delta_f1:.2f}%, beyond the '
              f'{tolerance:.1f}% tolerance.')
        print('      Run quantization-aware training: scripts/quantize.py --qat')
    print('=' * 66)

    return {
        'fp32': {**fp32_metrics, **fp32_latency},
        'int8': {**int8_metrics, **int8_latency},
        'delta_macro_f1': delta_f1,
        'passed': passed,
        'runtime': 'CPUExecutionProvider',
    }

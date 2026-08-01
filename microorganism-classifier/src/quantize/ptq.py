"""Post-training static quantization to INT8 via ONNX Runtime.

This is the primary path to a deployable model. It needs no retraining -- only
a few hundred representative images to measure activation ranges -- and takes
the model from roughly 27 MB to roughly 7 MB, which is what lets it run on a
small GPU or a plain CPU.

Calibration data goes through the *validation* transform, not the training one.
Measuring activation ranges through heavy augmentation would fit the quantizer
to distortions the model never sees at deployment.
"""

import os

import numpy as np
import torch
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


class ImageCalibrationReader(CalibrationDataReader):
    """Feeds calibration images to the quantizer one batch at a time."""

    def __init__(self, dataset, num_samples=300, batch_size=8, seed=42):
        rng = np.random.default_rng(seed)
        n = min(num_samples, len(dataset))
        self.indices = rng.choice(len(dataset), size=n, replace=False)
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_samples = n
        self._batches = None

    def _build(self):
        for start in range(0, len(self.indices), self.batch_size):
            chunk = self.indices[start:start + self.batch_size]
            images = torch.stack([self.dataset[int(i)][0] for i in chunk])
            yield {'input': images.numpy()}

    def get_next(self):
        if self._batches is None:
            self._batches = self._build()
        return next(self._batches, None)

    def rewind(self):
        self._batches = None


CALIBRATION_METHODS = {
    'minmax': CalibrationMethod.MinMax,
    'percentile': CalibrationMethod.Percentile,
    'entropy': CalibrationMethod.Entropy,
}


def quantize(fp32_path, int8_path, calibration_dataset,
             num_samples=128, batch_size=8, method='minmax'):
    """Quantize an ONNX model to INT8.

    Uses QDQ format with per-channel symmetric weights, which is what CUDA,
    TensorRT, and the CPU provider all consume well.

    Calibration method defaults to min/max with a moving average. Percentile
    and entropy calibration handle GELU's occasional large outliers better in
    principle, but both retain a full activation histogram for every tensor in
    the graph across every calibration batch, which for a transformer means
    tens of gigabytes and an out-of-memory kill. Moving-average min/max damps
    the same outliers at a fraction of the cost.
    """
    prepared = fp32_path.replace('.onnx', '_prepared.onnx')
    # Symbolic shape inference asserts on the Reshape that MultiheadAttention
    # emits when the batch axis is dynamic. It is an optimisation pass, not a
    # correctness requirement, so it is skipped; ONNX shape inference and the
    # graph optimisations still run.
    quant_pre_process(fp32_path, prepared, skip_symbolic_shape=True)

    reader = ImageCalibrationReader(calibration_dataset, num_samples, batch_size)
    print(f'calibrating on {reader.num_samples} images ({method})')

    extra = {}
    if method == 'minmax':
        extra = {'CalibMovingAverage': True, 'CalibMovingAverageConstant': 0.01}
    elif method == 'percentile':
        extra = {'CalibPercentile': 99.999}

    quantize_static(
        model_input=prepared,
        model_output=int8_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        calibrate_method=CALIBRATION_METHODS[method],
        extra_options=extra,
    )

    os.remove(prepared)

    fp32_mb = os.path.getsize(fp32_path) / 1e6
    int8_mb = os.path.getsize(int8_path) / 1e6
    print(f'{fp32_path}  {fp32_mb:.2f} MB')
    print(f'{int8_path}  {int8_mb:.2f} MB  ({fp32_mb / int8_mb:.2f}x smaller)')

    return int8_path

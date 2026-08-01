"""ONNX Runtime inference with calibrated confidence and an abstain path.

Everything the server needs to turn an uploaded image into a tier lives here:
preprocessing identical to validation, the quantized session, temperature
scaling, and the out-of-distribution check that keeps a blurry or empty field
from producing a confident verdict.

Serving runs the ONNX graph rather than the PyTorch model on purpose: the
artifact the benchmark signed off on is the ONNX graph, so serving anything
else means serving a model whose accuracy was never measured. Preprocessing is
reimplemented in numpy for the same reason it matters -- it removes torch and
torchvision from the deployment image entirely. ``test_engine.py`` pins it
against ``get_val_transforms`` so the two cannot drift apart silently.
"""

import io
import json
import os
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.inference.risk import RiskAssessor

# Tried in order when no explicit model path is given. FP32 is a fallback so a
# machine that has only run the export step can still serve.
MODEL_PREFERENCE = ('model_int8.onnx', 'model_fp32.onnx')


def resolve_model(model_dir='checkpoints/onnx', allow_failed_int8=False):
    """Best available ONNX graph in a directory, INT8 first.

    INT8 is skipped when ``model_meta.json`` records that it failed its own
    accuracy gate. Quantization damage is not visible at serve time -- the
    model still returns confident-looking predictions, they are just wrong --
    so preferring the smaller file on size alone would ship a model the
    benchmark already rejected. Falling back to FP32 costs memory and latency,
    which are recoverable; shipping a 31% macro-F1 model is not.

    Pass ``allow_failed_int8=True`` to serve it anyway, e.g. to reproduce the
    failure against the running service.
    """
    benchmark = {}
    meta_path = os.path.join(model_dir, 'model_meta.json')
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as fh:
                benchmark = json.load(fh).get('benchmark') or {}
        except (OSError, json.JSONDecodeError):
            # Unreadable metadata is not a reason to fail model selection; the
            # engine reads the same file next and will report the problem.
            benchmark = {}

    int8_rejected = benchmark.get('passed') is False and not allow_failed_int8

    for name in MODEL_PREFERENCE:
        path = os.path.join(model_dir, name)
        if not os.path.exists(path):
            continue
        if name == 'model_int8.onnx' and int8_rejected:
            delta = benchmark.get('delta_macro_f1')
            print(
                'WARNING: skipping model_int8.onnx -- it failed the accuracy '
                f'gate ({delta:+.2f} macro-F1). Serving FP32 instead. '
                'Re-run scripts/quantize.py with a different calibration '
                'method, or use MODEL_PATH to override.'
                if isinstance(delta, (int, float)) else
                'WARNING: skipping model_int8.onnx -- it failed the accuracy '
                'gate. Serving FP32 instead.'
            )
            continue
        return path

    if int8_rejected and os.path.exists(os.path.join(model_dir, 'model_int8.onnx')):
        raise FileNotFoundError(
            f'the only model in {model_dir} is model_int8.onnx, which failed '
            'its accuracy gate; re-run scripts/quantize.py or set MODEL_PATH '
            'explicitly to serve it anyway'
        )
    raise FileNotFoundError(
        f'no ONNX model in {model_dir}; run scripts/quantize.py first')


MEAN = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
STD = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def preprocess(image, img_size=224, mean=MEAN, std=STD):
    """PIL image -> a (1, 3, size, size) normalised float32 batch.

    Equivalent to ``get_val_transforms``, but in numpy, which keeps torch and
    torchvision out of the deployment image. torchvision's Resize delegates to
    PIL for PIL input, so a plain ``Image.resize`` with the same filter is the
    same operation rather than an approximation of it -- ``test_serving.py``
    pins the two together so they cannot drift apart silently.

    Module level so it can be tested without constructing an ONNX session.
    """
    image = image.convert('RGB').resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((arr - mean) / std)[None, ...]


class InferenceEngine:
    def __init__(self, model_path, meta_path, knowledge_path='knowledge/taxa.json',
                 confidence_threshold=None, energy_threshold=None,
                 top_k=3, providers=None):
        """
        Args:
            model_path: ONNX graph to serve.
            meta_path: ``model_meta.json`` written beside it by
                ``scripts/quantize.py``. Class order lives here and nowhere
                else -- it is not recoverable from the graph, and getting it
                wrong silently relabels every prediction.
            confidence_threshold, energy_threshold: overrides, normally passed
                from ``configs/default.yaml``. ``None`` means use the fitted
                calibration.
        """
        with open(meta_path) as fh:
            meta = json.load(fh)

        self.classes = meta['classes']
        self.img_size = meta['img_size']
        self.model_path = model_path
        self.top_k = top_k

        calibration = meta.get('calibration') or {}
        # Temperature comes from the fitted calibration. Falling back to 1.0
        # means raw softmax, which is overconfident -- so it is surfaced rather
        # than applied silently.
        self.temperature = float(calibration.get('temperature') or 1.0)
        self.calibrated = bool(calibration)
        if not self.calibrated:
            print('WARNING: no calibration found; confidence will be uncalibrated')

        # A fitted energy threshold beats the config default, which is only a
        # placeholder until real validation data has been seen: the threshold
        # is a logit-scale quantity and a hand-written value cannot know the
        # logit scale of the checkpoint actually being served.
        self.energy_threshold = (
            energy_threshold
            if energy_threshold is not None
            else calibration.get('energy_threshold', -2.0)
        )

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, opts,
            providers=providers or ort.get_available_providers(),
        )
        self.provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name

        # A graph whose head does not match the metadata means the two came
        # from different runs. Every prediction after that point is mislabelled,
        # so it has to fail at load rather than at inference.
        num_outputs = self.session.get_outputs()[0].shape[-1]
        if isinstance(num_outputs, int) and num_outputs != len(self.classes):
            raise ValueError(
                f'{model_path} emits {num_outputs} logits but {meta_path} lists '
                f'{len(self.classes)} classes; re-run scripts/quantize.py'
            )

        self.assessor = RiskAssessor(
            knowledge_path,
            confidence_threshold=(
                confidence_threshold if confidence_threshold is not None else 0.55),
            energy_threshold=self.energy_threshold,
        )

        missing = self.assessor.coverage(self.classes)
        if missing:
            print(f'WARNING: {len(missing)} classes have no knowledge base entry '
                  f'and will resolve to orange: {missing[:5]}')

        self.mean = MEAN
        self.std = STD

    @property
    def quantized(self):
        return self.model_path.endswith('int8.onnx')

    def preprocess(self, image):
        """Match get_val_transforms exactly, without a torch dependency."""
        return preprocess(image, self.img_size, self.mean, self.std)

    def classify(self, image, top_k=None):
        """Image -> ranked calibrated predictions and an OOD score.

        Kept separate from :meth:`predict` so the model half can be tested
        without the tier logic, and so the tier logic keeps its independence
        from anything that loads weights.
        """
        if isinstance(image, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image))
        tensor = self.preprocess(image)

        logits = self.session.run(
            None, {self.input_name: tensor})[0][0].astype(np.float64)

        # Temperature scaling. Applied before softmax, so it changes how
        # confident the model claims to be without changing which class wins.
        scaled = logits / self.temperature
        shifted = scaled - scaled.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()

        # Energy over the calibrated logits, matching how the threshold was
        # fitted in src.training.calibrate. Softmax confidence alone cannot
        # detect an unfamiliar input, because it is normalised and will always
        # sum to one. Computed in shifted form for numerical stability.
        energy = float(-np.log(np.exp(shifted).sum()) - scaled.max())

        order = np.argsort(-probs)[:max(1, top_k or self.top_k)]
        predictions = [
            {'class_name': self.classes[int(i)],
             'confidence': float(probs[int(i)]),
             'class_index': int(i)}
            for i in order
        ]
        return predictions, energy

    def predict(self, image, top_k=None):
        """Full screening result: identification plus risk tier."""
        start = time.perf_counter()
        predictions, energy = self.classify(image, top_k)

        result = self.assessor.assess(predictions, energy=energy)
        result['latency_ms'] = round((time.perf_counter() - start) * 1000, 2)
        result['provider'] = self.provider
        result['quantized'] = self.quantized
        return result

    def info(self):
        return {
            'model': os.path.basename(self.model_path),
            'size_mb': round(os.path.getsize(self.model_path) / 1e6, 2),
            'quantized': self.quantized,
            'num_classes': len(self.classes),
            'img_size': self.img_size,
            'calibrated': self.calibrated,
            'temperature': self.temperature,
            'energy_threshold': self.energy_threshold,
            'confidence_threshold': self.assessor.confidence_threshold,
            'top_k': self.top_k,
            'provider': self.provider,
            'knowledge_version': self.assessor.version,
        }

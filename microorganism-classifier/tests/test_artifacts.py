"""Checks on the exported artifacts themselves.

These are the assertions that need a real trained checkpoint, so they skip
cleanly on a fresh clone. Preprocessing, model resolution, and the HTTP layer
are covered without weights in test_serving.py; what is left here is whether
the thing actually shipped behaves like the thing that was measured.
"""

import os

import numpy as np
import pytest
import torch
from PIL import Image

MODEL_DIR = 'checkpoints/onnx'
META_PATH = os.path.join(MODEL_DIR, 'model_meta.json')
CKPT_PATH = 'checkpoints/hybrid/best_model.pth'


def noise_image(seed, size=256):
    return Image.fromarray(
        np.random.default_rng(seed).integers(
            0, 256, (size, size, 3), dtype=np.uint8), 'RGB')


@pytest.fixture(scope='module')
def engine():
    from src.inference.engine import InferenceEngine, resolve_model

    if not os.path.exists(META_PATH):
        pytest.skip('no exported model; run scripts/quantize.py')
    return InferenceEngine(resolve_model(MODEL_DIR), META_PATH, 'knowledge/taxa.json')


class TestServedModel:
    def test_head_width_matches_the_class_list(self, engine):
        """A mismatch here silently relabels every prediction."""
        assert engine.session.get_outputs()[0].shape[-1] == len(engine.classes)

    def test_calibration_was_loaded(self, engine):
        """Without it the confidence threshold gates on raw, overconfident softmax."""
        assert engine.calibrated
        assert engine.temperature > 0

    def test_predictions_are_ranked_and_normalised(self, engine):
        predictions, _ = engine.classify(noise_image(1))
        confidences = [p['confidence'] for p in predictions]
        assert confidences == sorted(confidences, reverse=True)
        assert all(0.0 <= c <= 1.0 for c in confidences)

    def test_inference_is_deterministic(self, engine):
        image = noise_image(3)
        first, _ = engine.classify(image)
        second, _ = engine.classify(image)
        assert first[0]['class_name'] == second[0]['class_name']
        assert first[0]['confidence'] == pytest.approx(second[0]['confidence'])

    def test_noise_never_reads_as_safe(self, engine):
        """The one failure with real consequences.

        Random noise is not microscopy. The abstain path should catch it, and
        green in particular must never come back.
        """
        tiers = {engine.predict(noise_image(seed))['tier'] for seed in range(8)}
        assert 'green' not in tiers, f'noise produced a green verdict: {tiers}'

    def test_known_organisms_are_not_all_abstained(self, engine):
        """Guards the opposite failure: a threshold so tight nothing resolves.

        An abstain path that refuses real training-distribution images is not
        cautious, it is broken.
        """
        from src.data.manifest import load_classes

        roots = {'emds7': 'data/raw/EMDS-7', 'dibas': 'data/raw/DIBaS'}
        checked, resolved = 0, 0
        for class_name in load_classes('data/classes.json')[:12]:
            source, name = class_name.split('/', 1)
            folder = os.path.join(roots[source], name)
            if not os.path.isdir(folder):
                continue
            images = [f for f in sorted(os.listdir(folder))
                      if f.lower().endswith('.png')]
            if not images:
                continue
            checked += 1
            with open(os.path.join(folder, images[0]), 'rb') as fh:
                if engine.predict(fh.read())['tier'] != 'inconclusive':
                    resolved += 1

        if not checked:
            pytest.skip('no raw images on disk')
        assert resolved / checked >= 0.75, (
            f'only {resolved}/{checked} known organisms resolved to a tier; '
            'the energy threshold is too aggressive'
        )


class TestQuantization:
    def test_int8_is_substantially_smaller(self):
        fp32 = os.path.join(MODEL_DIR, 'model_fp32.onnx')
        int8 = os.path.join(MODEL_DIR, 'model_int8.onnx')
        if not (os.path.exists(fp32) and os.path.exists(int8)):
            pytest.skip('no quantized model; run scripts/quantize.py')

        ratio = os.path.getsize(fp32) / os.path.getsize(int8)
        assert ratio > 2.5, f'INT8 model is only {ratio:.2f}x smaller'

    def test_int8_accuracy_stayed_within_tolerance(self):
        """The benchmark verdict recorded at export time.

        EfficientNet passed this in FP32 and lost 68 points of macro-F1 in INT8;
        the check exists so that kind of regression cannot ship silently.
        """
        import json

        if not os.path.exists(META_PATH):
            pytest.skip('no exported model')
        with open(META_PATH) as fh:
            benchmark = json.load(fh).get('benchmark')
        if not benchmark:
            pytest.skip('no benchmark recorded')

        assert benchmark['passed'], (
            f'INT8 macro-F1 moved {benchmark["delta_macro_f1"]:+.2f} points'
        )


class TestGraphMatchesCheckpoint:
    def test_onnx_agrees_with_the_torch_model(self):
        """Guards against serving a graph exported from different weights."""
        import onnxruntime as ort

        from src.data.manifest import load_classes
        from src.models.hybrid_model import build_model
        from src.utils.config import load_config

        fp32 = os.path.join(MODEL_DIR, 'model_fp32.onnx')
        if not (os.path.exists(fp32) and os.path.exists(CKPT_PATH)):
            pytest.skip('no exported model or checkpoint')

        config = load_config('configs/default.yaml')
        classes = load_classes(config['data']['classes'])
        model = build_model(config, len(classes))
        model.load_state_dict(
            torch.load(CKPT_PATH, map_location='cpu',
                       weights_only=False)['model_state_dict'])
        model.eval()

        size = config['data']['img_size']
        x = torch.randn(4, 3, size, size)
        with torch.no_grad():
            torch_out = model(x).numpy()

        session = ort.InferenceSession(fp32, providers=['CPUExecutionProvider'])
        onnx_out = session.run(None, {'input': x.numpy()})[0]

        assert (torch_out.argmax(1) == onnx_out.argmax(1)).all()

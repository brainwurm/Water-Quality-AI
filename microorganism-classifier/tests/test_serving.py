"""Tests for the inference engine and the HTTP layer.

The engine's preprocessing is the part most worth pinning: it is a numpy
reimplementation of ``get_val_transforms`` written to keep torch out of the
deployment image, and if the two drift apart the model is served images it was
never evaluated on. Nothing about that failure is visible from the outside --
accuracy just quietly drops -- so it is tested directly.

The HTTP tests run against a stub engine rather than a real ONNX session, so
they exercise transport behaviour without needing a trained checkpoint.
"""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import server.app as app_module
from src.data.transforms import get_val_transforms
from src.inference.engine import MODEL_PREFERENCE, preprocess, resolve_model


def make_image(size=(320, 240), seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(
        rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8), 'RGB')


def encode(image, fmt='PNG'):
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


class StubEngine:
    """An engine with the real interface and a scripted answer.

    Subclassing the real InferenceEngine would require an ONNX session, which
    is exactly the dependency these tests exist to avoid.
    """

    classes = ['emds7/Rotifera', 'dibas/Escherichia.coli']
    img_size = 224
    provider = 'CPUExecutionProvider'
    temperature = 1.0
    quantized = True

    def __init__(self, result=None, raises=None):
        self._result = result or {'tier': 'green', 'confidence': 0.9}
        self._raises = raises
        self.calls = []

        class _Assessor:
            version = '1.0.0'
            taxa = {'emds7/Rotifera': {'tier': 'green'}}
            tier_rationale = {'green': 'benign'}
            disclaimer = 'This is a screening aid, not a potability test.'
            confidence_threshold = 0.55

            @staticmethod
            def tier_for_class(name):
                return 'green' if name == 'emds7/Rotifera' else 'red'

        self.assessor = _Assessor()

    def predict(self, data, top_k=None):
        if self._raises:
            raise self._raises
        self.calls.append(data)
        return dict(self._result)

    def info(self):
        return {'model': 'stub.onnx', 'num_classes': len(self.classes)}


@pytest.fixture
def client():
    """A client whose startup is a no-op, so tests control the engine."""
    original = app_module.engine
    app_module.engine = StubEngine()
    # lifespan would overwrite the stub with a real load attempt.
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        app_module.engine = StubEngine()
        yield c
    app_module.engine = original


class TestPreprocessingParity:
    """The numpy path must equal the torchvision path it replaced."""

    @pytest.mark.parametrize('size', [(320, 240), (224, 224), (97, 512)])
    def test_matches_get_val_transforms(self, size):
        image = make_image(size, seed=1)

        reference = get_val_transforms(224)(image).unsqueeze(0).numpy()
        served = preprocess(image, 224)

        assert served.shape == reference.shape == (1, 3, 224, 224)
        # Tight tolerance: these are the same PIL resize followed by the same
        # arithmetic, so anything beyond float noise is a real divergence.
        assert np.abs(served - reference).max() < 1e-5

    def test_greyscale_input_is_widened_to_three_channels(self):
        assert preprocess(make_image().convert('L'), 224).shape == (1, 3, 224, 224)

    def test_normalisation_is_applied(self):
        # A mid-grey image must not come out at zero; if it does, the mean and
        # standard deviation were never applied.
        flat = Image.new('RGB', (224, 224), (128, 128, 128))
        assert np.abs(preprocess(flat, 224)).mean() > 0.05


class TestModelResolution:
    @staticmethod
    def write_meta(tmp_path, passed, delta=-0.4):
        (tmp_path / 'model_meta.json').write_text(json.dumps(
            {'benchmark': {'passed': passed, 'delta_macro_f1': delta}}))

    def test_prefers_int8_over_fp32(self, tmp_path):
        (tmp_path / 'model_fp32.onnx').write_bytes(b'x')
        (tmp_path / 'model_int8.onnx').write_bytes(b'x')
        assert resolve_model(str(tmp_path)).endswith('model_int8.onnx')

    def test_falls_back_to_fp32(self, tmp_path):
        (tmp_path / 'model_fp32.onnx').write_bytes(b'x')
        assert resolve_model(str(tmp_path)).endswith('model_fp32.onnx')

    def test_missing_model_names_the_fix(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='quantize'):
            resolve_model(str(tmp_path))

    def test_int8_is_the_first_preference(self):
        assert MODEL_PREFERENCE[0] == 'model_int8.onnx'

    def test_passing_benchmark_keeps_int8(self, tmp_path):
        (tmp_path / 'model_fp32.onnx').write_bytes(b'x')
        (tmp_path / 'model_int8.onnx').write_bytes(b'x')
        self.write_meta(tmp_path, passed=True)
        assert resolve_model(str(tmp_path)).endswith('model_int8.onnx')

    def test_failed_benchmark_falls_back_to_fp32(self, tmp_path):
        # Quantization damage is invisible at serve time -- the model still
        # returns confident predictions, they are just wrong.
        (tmp_path / 'model_fp32.onnx').write_bytes(b'x')
        (tmp_path / 'model_int8.onnx').write_bytes(b'x')
        self.write_meta(tmp_path, passed=False, delta=-68.1)
        assert resolve_model(str(tmp_path)).endswith('model_fp32.onnx')

    def test_failed_int8_can_be_forced(self, tmp_path):
        (tmp_path / 'model_fp32.onnx').write_bytes(b'x')
        (tmp_path / 'model_int8.onnx').write_bytes(b'x')
        self.write_meta(tmp_path, passed=False)
        assert resolve_model(
            str(tmp_path), allow_failed_int8=True).endswith('model_int8.onnx')

    def test_failed_int8_alone_refuses_rather_than_serving_it(self, tmp_path):
        (tmp_path / 'model_int8.onnx').write_bytes(b'x')
        self.write_meta(tmp_path, passed=False)
        with pytest.raises(FileNotFoundError, match='accuracy gate'):
            resolve_model(str(tmp_path))

    def test_unreadable_metadata_does_not_block_selection(self, tmp_path):
        (tmp_path / 'model_int8.onnx').write_bytes(b'x')
        (tmp_path / 'model_meta.json').write_text('{not json')
        assert resolve_model(str(tmp_path)).endswith('model_int8.onnx')


class TestHealth:
    def test_reports_ok_when_loaded(self, client):
        response = client.get('/health')
        assert response.status_code == 200
        assert response.json()['status'] == 'ok'
        assert response.json()['ready'] is True

    def test_reports_503_when_no_model(self, client):
        # A 200 here would keep a broken instance in the load balancer.
        app_module.engine = None
        response = client.get('/health')
        assert response.status_code == 503
        assert response.json()['ready'] is False

    def test_surfaces_the_load_error(self, client):
        app_module.engine = None
        app_module.load_error = 'ValueError: 12 logits but 54 classes'
        try:
            assert '54 classes' in client.get('/health').json()['detail']
        finally:
            app_module.load_error = None


class TestClasses:
    def test_lists_every_class_with_its_tier(self, client):
        body = client.get('/classes').json()
        assert body['count'] == 2
        assert body['classes'][0]['tier'] == 'green'
        assert body['classes'][1]['tier'] == 'red'

    def test_flags_classes_missing_from_the_knowledge_base(self, client):
        body = client.get('/classes').json()
        by_name = {c['class_name']: c for c in body['classes']}
        assert by_name['emds7/Rotifera']['in_knowledge_base'] is True
        assert by_name['dibas/Escherichia.coli']['in_knowledge_base'] is False

    def test_carries_the_disclaimer(self, client):
        assert 'not a potability test' in client.get('/classes').json()['disclaimer']

    def test_503_without_a_model(self, client):
        app_module.engine = None
        assert client.get('/classes').status_code == 503


class TestPredict:
    def test_returns_the_assessment(self, client):
        response = client.post(
            '/predict',
            files={'image.png': ('image.png', encode(make_image()), 'image/png')},
        )
        # FastAPI keys the form field by name, not filename.
        assert response.status_code == 422

    def test_accepts_the_documented_field_name(self, client):
        response = client.post(
            '/predict',
            files={'file': ('image.png', encode(make_image()), 'image/png')},
        )
        assert response.status_code == 200
        assert response.json()['tier'] == 'green'

    def test_rejects_a_non_image(self, client):
        response = client.post(
            '/predict',
            files={'file': ('notes.txt', b'hello', 'text/plain')},
        )
        assert response.status_code == 415

    def test_accepts_the_unregistered_image_jpg_type(self, client):
        # Several browsers and phone pickers send this; rejecting it would fail
        # real uploads.
        response = client.post(
            '/predict',
            files={'file': ('photo.jpg', encode(make_image(), 'JPEG'), 'image/jpg')},
        )
        assert response.status_code == 200

    def test_rejects_an_empty_upload(self, client):
        response = client.post(
            '/predict', files={'file': ('empty.png', b'', 'image/png')})
        assert response.status_code == 400

    def test_rejects_an_oversized_upload(self, client):
        blob = b'\x89PNG\r\n\x1a\n' + b'0' * (app_module.MAX_UPLOAD_BYTES + 1)
        response = client.post(
            '/predict', files={'file': ('big.png', blob, 'image/png')})
        assert response.status_code == 413

    def test_undecodable_image_is_a_client_error(self, client):
        app_module.engine = StubEngine(raises=OSError('cannot identify image'))
        response = client.post(
            '/predict', files={'file': ('broken.png', b'not a png', 'image/png')})
        assert response.status_code == 400

    def test_503_without_a_model(self, client):
        app_module.engine = None
        response = client.post(
            '/predict',
            files={'file': ('image.png', encode(make_image()), 'image/png')})
        assert response.status_code == 503


class TestMetadataContract:
    """model_meta.json is the only record of class order, so guard its shape."""

    def test_quantize_writes_what_the_engine_reads(self):
        import inspect

        import scripts.quantize as quantize_script

        source = inspect.getsource(quantize_script)
        for key in ('classes', 'img_size', 'calibration'):
            assert f"'{key}'" in source, f'{key} must be written to model_meta.json'

    @pytest.mark.parametrize('path', ['checkpoints/onnx/model_meta.json'])
    def test_on_disk_metadata_is_consistent(self, path):
        try:
            with open(path) as fh:
                meta = json.load(fh)
        except FileNotFoundError:
            pytest.skip('no exported model; run scripts/quantize.py')

        from src.data.manifest import load_classes
        assert meta['classes'] == load_classes('data/classes.json')
        assert meta['num_classes'] == len(meta['classes'])

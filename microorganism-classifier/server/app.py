"""FastAPI service for microorganism screening.

    uvicorn server.app:app --reload
"""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.engine import InferenceEngine, resolve_model
from src.utils.config import load_config

MODEL_DIR = os.getenv('MODEL_DIR', 'checkpoints/onnx')
MODEL_PATH = os.getenv('MODEL_PATH')
META_PATH = os.getenv('META_PATH', os.path.join(MODEL_DIR, 'model_meta.json'))
KNOWLEDGE_PATH = os.getenv('KNOWLEDGE_PATH', 'knowledge/taxa.json')
CONFIG_PATH = os.getenv('CONFIG_PATH', 'configs/default.yaml')

# CPU by default, even on Apple silicon where CoreML is available. CoreML
# absorbs only 140 of the graph's 950 nodes and splits the rest into ~70
# partitions, so it measures ~4x slower than CPU here (27ms vs 7.4ms) and
# shifts confidences slightly. CPU is also the provider the INT8 accuracy
# benchmark in model_meta.json ran under, so this serves the artifact that
# was actually signed off. Override with PROVIDERS to measure the difference.
PROVIDERS = [p for p in os.getenv('PROVIDERS', 'CPUExecutionProvider').split(',') if p]

# Frames arrive roughly twice a second from the live view, so the cap is sized
# for a JPEG still rather than a file upload of any kind.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
# 'image/jpg' is not a registered media type but is what several browsers and
# phone camera pickers actually send, so rejecting it would fail real uploads.
ALLOWED_TYPES = {'image/jpeg', 'image/jpg', 'image/png', 'image/webp',
                 'image/bmp', 'image/tiff'}

engine: InferenceEngine | None = None
# Why the model failed to load, so /health can say more than "no model".
load_error: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model once at startup, not per request.

    A missing model is reported through /health rather than crashing the
    process, so the UI can show a useful message instead of a dead connection.
    """
    global engine, load_error
    try:
        path = MODEL_PATH or resolve_model(MODEL_DIR)
        inference_cfg = load_config(CONFIG_PATH).get('inference', {})
        engine = InferenceEngine(
            path, META_PATH, KNOWLEDGE_PATH,
            confidence_threshold=inference_cfg.get('confidence_threshold'),
            # None keeps the threshold fitted during calibration, which travels
            # with the model. The config value is only a fallback for a
            # checkpoint that was never calibrated: the threshold is a
            # logit-scale quantity, and a hand-written number cannot know the
            # logit scale of the checkpoint actually being served.
            energy_threshold=None,
            top_k=inference_cfg.get('top_k', 3),
            providers=PROVIDERS,
        )
        load_error = None
        print(f'Loaded {path} on {engine.provider}')
        print(f'{len(engine.classes)} classes, knowledge base '
              f'v{engine.assessor.version}, T={engine.temperature:.4f}')
        if not engine.quantized:
            print('NOTE: serving the FP32 graph; run scripts/quantize.py for INT8.')
    except Exception as exc:  # noqa: BLE001 - reported through /health
        # Catching broadly on purpose: a corrupt graph or unreadable metadata
        # should leave the process up and explaining itself, not crash-looping
        # with the reason buried in a log.
        engine = None
        load_error = f'{type(exc).__name__}: {exc}'
        print(f'ERROR: could not load model: {load_error}')

    yield
    engine = None


app = FastAPI(
    title='Microorganism Screening API',
    description='Hybrid CNN-Transformer water sample screening. '
                'A screening aid, not a potability test.',
    version='1.0.0',
    lifespan=lifespan,
)

# Scoped to local dev origins. Widen deliberately when deploying, rather than
# shipping a wildcard.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        'ALLOWED_ORIGINS',
        'http://localhost:5173,http://127.0.0.1:5173',
    ).split(','),
    allow_credentials=False,
    allow_methods=['GET', 'POST'],
    allow_headers=['*'],
)


def _require_engine() -> InferenceEngine:
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail=load_error or
            'Model not loaded. Run scripts/train.py then scripts/quantize.py.',
        )
    return engine


@app.get('/health')
def health():
    """Readiness, plus enough detail to diagnose a bad deployment.

    Returns 503 when there is no model. A health check that reports 200 while
    unable to serve is worse than none at all, because it keeps a broken
    instance in the load balancer.
    """
    if engine is None:
        return JSONResponse(
            {
                'status': 'no_model',
                'ready': False,
                'detail': load_error or
                f'No ONNX model in {MODEL_DIR}. Run scripts/train.py then '
                'scripts/quantize.py.',
            },
            status_code=503,
        )
    return {'status': 'ok', 'ready': True, **engine.info()}


@app.get('/classes')
def classes():
    """Every class the model can predict, with its tier and coverage flag.

    The tier is included so a client never has to reimplement the mapping, and
    ``in_knowledge_base`` makes the orange-by-default classes visible rather
    than letting them look like deliberate assessments.
    """
    active = _require_engine()
    return {
        'classes': [
            {
                'class_name': name,
                'class_index': i,
                'tier': active.assessor.tier_for_class(name),
                'in_knowledge_base': name in active.assessor.taxa,
            }
            for i, name in enumerate(active.classes)
        ],
        'count': len(active.classes),
        'knowledge_version': active.assessor.version,
        'tier_rationale': active.assessor.tier_rationale,
        'disclaimer': active.assessor.disclaimer,
    }


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    active = _require_engine()

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f'Unsupported image type {file.content_type}. '
                   f'Send one of: {", ".join(sorted(ALLOWED_TYPES))}.',
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail='The uploaded file was empty.')
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f'Image is {len(data) / 1e6:.1f} MB, over the '
                   f'{MAX_UPLOAD_BYTES / 1e6:.0f} MB limit. Reduce the resolution '
                   'and try again.',
        )

    try:
        return active.predict(data)
    except HTTPException:
        raise
    except Exception as exc:
        # Decode failures are the common case here and are the user's to fix.
        raise HTTPException(
            status_code=400,
            detail=f'Could not read that image: {exc}',
        ) from exc

# Microorganism Screening — Hybrid CNN-Transformer

Identifies microorganisms in water-sample microscopy and maps the result to a
consumption risk tier, served through a responsive web interface that reads
from a microscope camera adapter or an uploaded image.

> **This is a screening aid, not a potability test.** Tiers are derived from the
> identified organism, not from a laboratory water analysis. Neither source
> dataset labels water as drinkable. Do not use this tool as the basis for
> deciding whether water is safe to drink.

## What it does

- **Identifies** 54 classes across EMDS-7 (environmental microorganisms) and
  DiBaS (Gram-stained bacteria) with a hybrid CNN-Transformer.
- **Quantizes** to INT8 for deployment on modest hardware — 24.4 MB → 6.5 MB
  with no measurable accuracy cost.
- **Assesses** risk as Red / Orange / Green, or **Inconclusive** when the model
  is not confident enough to assert anything.
- **Explains** what was found and what consumption could do, from a curated
  knowledge base rather than generated text.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# No datasets yet? Generate stand-ins so everything runs end to end.
python scripts/make_synthetic.py
python scripts/prepare_data.py

python scripts/train.py                 # trains, then calibrates confidence
python scripts/quantize.py              # exports ONNX, quantizes, benchmarks
uvicorn server.app:app --port 8000      # API on :8000

cd web && npm install && npm run dev    # UI on :5173
```

See [`data/README.md`](data/README.md) for the real EMDS-7 and DiBaS downloads.

## Architecture

```
Input 224×224×3
  └─ resnet18 (timm, features_only, stride 16)   → 14×14×256
  └─ 1×1 conv projection                          → 14×14×256
  └─ 196 patch tokens + CLS + learned positions
  └─ 4× pre-norm transformer encoder (d=256, 8 heads)
  └─ LayerNorm → Linear(256, 54)
```

6.07M parameters. The CNN reads local texture — stain uptake, cell wall
morphology, granularity — which is what separates species under a microscope.
The transformer reasons over the whole field of view, so a decision accounts
for how organisms are distributed rather than judging one patch in isolation.

**Why resnet18 and not efficientnet_b0.** EfficientNet is the smaller, stronger
FP32 backbone, and it was the original choice. It does not survive INT8: on
this pipeline it fell from 99.4% to 31.3% macro-F1, while the transformer half
quantized with no loss whatsoever. Depthwise separable convolutions have
per-channel activation ranges too wide for a per-tensor INT8 scale, and
EfficientNet is built almost entirely from them. ResNet's plain convolutions
and ReLU activations quantize cleanly. It costs ~2M more parameters and buys a
model that actually deploys.

| backbone | FP32 macro-F1 | INT8 macro-F1 | verdict |
|---|---|---|---|
| efficientnet_b0 | 99.37% | 31.25% | unusable |
| resnet18 | 99.37% | **99.37%** | shipped |

*(Measured on synthetic stand-in data — the comparison between backbones holds,
the absolute numbers mean nothing until real data is used.)*

## Quantization

Post-training static quantization via ONNX Runtime: QDQ format, per-channel
symmetric weights, calibrated on 300 held-out training images through the
validation transform.

| | FP32 | INT8 |
|---|---|---|
| size | 24.38 MB | **6.46 MB** (3.77×) |
| macro-F1 | 99.37% | 99.37% (+0.00) |
| p50 latency | 17.1 ms | **8.9 ms** (1.93×) |

Latency is measured on the ONNX Runtime **CPU** provider — Apple silicon has no
usable INT8 path, so these are not GPU numbers. The artifact is what a CUDA or
TensorRT provider consumes.

`scripts/quantize.py` fails with a non-zero exit if macro-F1 drops more than
1.5 points. That check is what caught the EfficientNet collapse.

## Safety design

The one failure with real consequences is a confident *safe* verdict on unsafe
water, so the system is biased against it at every layer:

- **Calibrated confidence.** Temperature scaling fitted on validation; raw
  softmax is overconfident, and the tier gate keys off a threshold.
- **Abstain path.** Below-threshold confidence or an energy-based
  out-of-distribution score returns **Inconclusive** and asserts no tier. The
  cutoff is fitted from validation energy at p99.5, so roughly 1 valid reading
  in 200 is refused rather than 1 in 20.
- **Worst-class-wins.** Any candidate above 20% confidence counts toward the
  tier, so a benign top match cannot mask a plausible pathogen behind it. When
  a secondary raises the tier, the interface names the organism responsible.
- **Unknown means orange, never green.** A model that has never seen an
  organism is not evidence the organism is safe.
- **Curated explanations.** Every sentence in the panel comes from a reviewed
  entry in `knowledge/taxa.json`. Nothing is generated, so no medical claim can
  be invented.
- **Green states its own limits** — it describes the identified organism only,
  and the model cannot see viruses, chemicals, or most bacteria.

## Interface

Full-bleed viewport with glass controls floating over it. The tier verdict is
the only saturated colour on screen and is carried by shape as well as hue, so
it survives red/green colour blindness. IBM Plex Sans and Plex Mono; tabular
figures so a live confidence readout does not jitter. Light and dark themes are
both built at token level, with the toggle overriding the OS preference.

The camera picker enumerates video inputs explicitly — a USB microscope adapter
presents as its own device and `facingMode: 'environment'` will never select
it. Live mode samples ~2 fps with skip-if-inflight so a slow response cannot
queue a backlog.

## Layout

```
configs/default.yaml      all hyperparameters and thresholds
knowledge/taxa.json       curated per-organism risk knowledge base
src/data/                 manifest, dataset, transforms
src/models/               HybridCNNTransformer
src/training/             trainer, temperature calibration
src/evaluation/           metrics, ECE, energy score
src/quantize/             ONNX export, PTQ, benchmark
src/inference/            serving engine, risk tier logic
server/app.py             FastAPI service
web/                      Vite + React + TypeScript UI
scripts/                  prepare_data, make_synthetic, train, calibrate,
                          evaluate, quantize
tests/                    73 tests
```

## Commands

```bash
pytest                                        # full suite
python scripts/evaluate.py --split test       # report + confusion + reliability
python scripts/calibrate.py --energy-percentile 99.9   # retune abstain, no retrain
python scripts/train.py --resume checkpoints/hybrid/last_model.pth
```

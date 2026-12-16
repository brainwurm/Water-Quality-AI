# Water Quality AI — Microorganism Screening

A hybrid CNN-Transformer that identifies microorganisms in microscopy images and
maps them to a water-safety tier, with a calibrated abstain path so uncertain
readings are reported as *Inconclusive* rather than resolved to a confident
answer.

Runs end to end on a laptop: quantized INT8 model, FastAPI service, React UI.

> **This is a screening aid, not a potability test.** Tiers are derived from the
> organism identified, not from a laboratory water analysis. Neither source
> dataset labels water as drinkable.

---

## Results

Measured on a held-out test split (850 images, 66 classes). The INT8 model is
what the service actually serves.

| Metric | FP32 | INT8 (served) |
|---|---|---|
| macro-F1 | 85.90% | **84.78%** |
| top-1 accuracy | 69.41% | **70.00%** |
| top-3 accuracy | 90.35% | **91.06%** |
| model size | 24.39 MB | **6.47 MB** (3.77× smaller) |
| p50 latency | 15.47 ms | **7.52 ms** (2.06× faster) |

Macro-F1 sits well above top-1 accuracy because a balanced sampler is carrying
the rare classes; macro-F1 is the more honest number for this label
distribution.

**Calibration.** Temperature scaling fits T = 0.762, cutting expected
calibration error from 0.137 to 0.091. With the 0.55 confidence gate applied,
the system declines about **26.5%** of inputs and is **80.1%** accurate on the
ones it answers — versus 40.0% on the ones it refuses. The gate is doing real
work rather than decorating the output.

### Held-out accuracy on the labelled half

The 70.0% top-1 above spans all 66 classes, including the 33 sparse EMDS-7
group codes. Scored on DIBaS alone -- the half with verified species names, and
the only half that can show a user an actual organism -- the same served INT8
model reaches **93.6% top-1 on its 110 held-out test images** (32 species, 0%
abstain).

**This is a narrower slice, not an improvement.** The model is unchanged; the
denominator is different. Both numbers are real, and the distance between them
*is* the EMDS-7 label problem rather than a tuning failure. They are reported
together because either one alone misrepresents the system.

Seven of the 110 are confidently wrong. The one that matters is
*Listeria monocytogenes* -> *Staphylococcus epidermidis* at 78% confidence: a
red-tier pathogen reported as orange. An aggregate accuracy number does not
show you that; reading the per-image failures does.

### Execution provider

CoreML is available on Apple silicon and is the wrong choice here. It absorbs
140 of the graph's 950 nodes and splits the remainder across ~70 partitions:

| Provider | p50 latency | Matches the accuracy gate? |
|---|---|---|
| CPU | **7.4 ms** | yes |
| CoreML | 27.0 ms | no -- shifts confidences |

The server defaults to CPU, which is also the provider `model_meta.json`
records the INT8 accuracy gate running under, so what ships is the artifact
that was actually signed off. `PROVIDERS` overrides it.

---

## Architecture

```
ResNet-18 (stage 3, stride 16)  ->  14x14 tokens
      |
      +--> 4-layer transformer encoder, 256-dim, 8 heads
                |
                +--> 66-class head  ->  temperature scaling  ->  risk tier
```

6.08M parameters. Two choices worth calling out, both driven by deployment
rather than benchmark scores:

- **ResNet-18, not EfficientNet.** EfficientNet is the stronger FP32 backbone,
  but it collapsed from 99.4% to 31.3% macro-F1 under post-training INT8
  quantization — its depthwise separable convolutions have per-channel
  activation ranges too wide for a per-tensor INT8 scale. ResNet's plain
  convolutions quantize cleanly. Costs ~2M parameters, buys a model that
  survives deployment.
- **Pre-norm transformer blocks.** Post-norm lets residual activations grow
  large enough to blow out an INT8 activation scale, and the damage only shows
  up after quantization, when it is expensive to diagnose.

## Safety design

The classifier is the easy half. The system is built so that being wrong is
survivable:

- **Temperature-scaled confidence**, fitted on held-out data, so the 0.55 gate
  means something.
- **Abstain path** — below the gate, the result is `Inconclusive` with no tier.
- **Energy-based OOD score** as a second signal against unfamiliar input.
- **INT8 accuracy gate** — `quantize.py` refuses to ship a quantized model that
  loses more than 1.5 macro-F1 points, and the server declines to serve one that
  failed its own benchmark rather than silently preferring the smaller file.

---

## Quick start

Requires Python 3.12 and Node 20+. The quantized model is committed, so
inference works without training anything.

Serving needs neither torch nor torchvision. The ONNX graph runs under
`onnxruntime` and preprocessing is reimplemented in numpy, pinned against
`get_val_transforms` by `test_engine.py` so the two cannot drift. A serving
environment is six packages and ~135 MB.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r microorganism-classifier/requirements-serve.txt
./run.sh
```

`requirements.txt` is the full environment, and is needed only to train,
quantize, or benchmark.

That brings up the API on `:8000` and the UI on `:5173`, waits until the model
is actually loaded, opens the browser, and shuts both down cleanly on Ctrl-C.
`--api-only` skips the UI; `--no-open` skips the browser.

To run the pieces by hand instead:

```bash
cd microorganism-classifier
python -m uvicorn server.app:app --port 8000    # API
cd web && npm install && npm run dev            # UI, proxies /api to the API
```

`GET /health` reports readiness, which model is loaded, and the calibration
constants in use.

### Training from scratch

Raw datasets are not redistributed here — see
`microorganism-classifier/data/README.md` for how to obtain DIBaS and EMDS-7.

```bash
python scripts/prepare_data.py     # build manifest + class list
python scripts/train.py            # trains, then calibrates the best checkpoint
python scripts/quantize.py         # ONNX export, INT8, benchmark gate
pytest                             # 78 tests
```

---

## Data

5,669 images across 66 classes — train 3,970 / val 849 / test 850.

| Source | Classes | Notes |
|---|---|---|
| DIBaS | 33 | Gram-stained clinical cultures, named to species |
| EMDS-7 | 33 | Environmental microscopy, labelled `G001`–`G040` |

**EMDS-7 labels are group codes, not species names.** The dataset ships numbered
groups without a published taxonomic mapping, so those classes are carried
through as codes rather than being assigned species names that could not be
verified. Half the label space is therefore unconfirmed taxonomy — a real
limitation, documented rather than papered over.

## Known limitations

Honest list, all measured:

- **Overfitting.** 97.5% train vs 69.5% validation accuracy. Heavier
  augmentation was tried and made it worse — see `docs/PROJECT_STATUS.md`.
- **A flat grey field returns a tier.** Five of six out-of-distribution test
  images correctly abstained; a uniform grey image returned `orange` at 0.65
  confidence. Blank frames are exactly what a lens cap produces.
- **The energy OOD check never fires in practice.** It flagged 0.59% of
  validation images and caught none of six deliberately garbage inputs. Every
  abstain currently comes from the confidence gate alone.
- **The green tier is unreachable.** All seven `green` entries in
  `knowledge/taxa.json` are keyed to EMDS-7 *species* names, but the model's
  EMDS-7 classes are `G001`-`G041` codes. 21 of 54 knowledge-base entries match
  no class the model can predict, so no input can currently return "safe" --
  every confident result is orange or red. Resolving the EMDS-7 mapping closes
  this and the unconfirmed-taxonomy limitation in one change.
- **INT8 damage is concentrated.** The aggregate passes, but
  *Staphylococcus epidermidis* drops from 80.0% to 33.3%. An average-based
  tolerance gate cannot see a single class collapsing.
- **Not a potability test.** DIBaS is clinical, EMDS-7 is environmental; neither
  characterises drinking water.

See [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) for current state,
decisions taken, and what comes next.

# Project Status — Water Quality AI

*Last updated: 2026-08-01*

A working summary of what exists, what it does, what it does not do, and what
the open decisions are.

---

## 1. What this is

An end-to-end screening tool: point it at a microscopy image, get back an
identified organism and a water-safety tier — or an explicit *Inconclusive* when
the model is not confident enough to be useful.

**It ships as a working system, not a notebook.** Trained model → calibration →
ONNX export → INT8 quantization → HTTP service → browser UI, with 78 tests
across the pipeline.

| Layer | Status |
|---|---|
| Data pipeline (5,669 images, 66 classes) | Working |
| Hybrid CNN-Transformer, 6.08M params | Trained, 50 epochs |
| Confidence calibration | Fitted, T = 0.762 |
| INT8 quantization + accuracy gate | Passing, 6.47 MB |
| FastAPI service | Running, `/health` `/classes` `/predict` |
| React UI, camera + upload | Working |
| Test suite | 78 passing |

---

## 2. Headline numbers

Held-out test split, 850 images. **INT8 is what actually serves.**

| | FP32 | INT8 |
|---|---|---|
| macro-F1 | 85.90% | **84.78%** |
| top-1 accuracy | 69.41% | **70.00%** |
| top-3 accuracy | 90.35% | **91.06%** |
| size | 24.39 MB | **6.47 MB** |
| p50 latency | 15.47 ms | **7.52 ms** |

Quantization cost ~1.1 points of macro-F1 to buy 3.8× smaller and 2.1× faster.

**Why macro-F1 and accuracy differ so much (85% vs 70%):** macro-F1 weights all
66 classes equally, top-1 accuracy is dominated by whichever classes are common.
A balanced sampler is deliberately lifting the rare classes. Macro-F1 is the
number that reflects the design intent; quoting only accuracy would understate
it, and quoting only macro-F1 would overstate real-world hit rate.

**What a user actually experiences.** The confidence gate refuses low-certainty
inputs: **26.5%** come back *Inconclusive*, and of the 73.5% that get a verdict,
**80.1%** are correct. On the refused set, accuracy would have been 40.0% — so
the gate is separating signal from noise, not just hedging.

---

## 3. Engineering decisions worth discussing

These are the parts where the interesting judgment lives.

**Chose the weaker backbone on purpose.** EfficientNet-B0 beat ResNet-18 in
FP32, then collapsed from 99.4% to 31.3% macro-F1 under INT8 — depthwise
separable convolutions have per-channel activation ranges that a per-tensor INT8
scale cannot represent. Switched to ResNet-18: ~2M more parameters, and a model
that survives the thing it has to survive. *Optimising the benchmark would have
shipped a broken product.*

**Caught fake metrics before they became claims.** An earlier iteration reported
99.4% macro-F1. It was trained on procedurally generated stand-in images, not
microscopy. The tell was the calibration temperature: T = 0.047, meaning the
model was so separable that every prediction came back at confidence 1.0 and the
abstain path could never fire. Retrained on real data; the honest number is
85.8%.

**Corrected a misread that had been driving the diagnosis.** The training loop's
validation loss (~6.8) was being compared against ln(66) = 4.19 and read as
"worse than random guessing — the model is confidently wrong." That loss is
class-weighted with label smoothing and is not comparable to that baseline.
Recomputed plain cross-entropy: **1.30**. The model was never pathological; the
metric was being misread.

**A failed experiment, kept and documented.** Attacked the overfitting gap with
heavier augmentation (scale-crop, erasing, more dropout, more weight decay).
Result: macro-F1 **85.8% → 78.3%**, accuracy 69.5% → 54.2%. Rolled back. The
diagnostic value is in *how* it failed — the train/val gap **widened** (38 points
vs 28), which is the signature of a train/eval distribution mismatch, not
over-regularisation: training on 70%-scale crops while evaluating on full frames
teaches features that are never tested. Both runs are archived and the config
carries the finding in comments.

**Refuses to ship a model that failed its own gate.** `quantize.py` benchmarks
INT8 against FP32 and records a pass/fail. The server reads that record and
falls back to FP32 rather than preferring the smaller file — quantization damage
is invisible at serve time, since a broken model still returns confident-looking
answers.

---

## 4. Known limitations

Stated plainly, because a screening tool for drinking water is the wrong place
to be vague.

**Half the label space is unconfirmed taxonomy.** 33 of 66 classes come from
EMDS-7, which ships numbered groups (`G001`–`G040`) with no published species
mapping. Those labels are carried through as codes. Assigning species names
would have been invention. *This is the next thing to resolve.*

**A blank grey image returns a contamination tier.** Of six deliberately
out-of-distribution inputs, five correctly abstained — noise, black, white, a
gradient, a coloured field. A uniform grey frame returned `orange`,
"Contamination indicators present", *Fusobacterium* at 0.65 confidence. That is
what a lens cap or an empty slide looks like.

**The energy-based OOD check is effectively inert.** It flagged 0.59% of
validation images — all of which the confidence gate had already caught — and
zero of the six garbage inputs. It is not producing false positives, but it is
not earning its place either. Every abstain currently comes from confidence
alone.

**INT8 damage is concentrated, and the gate cannot see it.** The aggregate
passes at −1.12 macro-F1, but *Staphylococcus epidermidis* falls 80.0% → 33.3%
and *S. saprophyticus* 100% → 75%. A tolerance on the mean will never catch one
class collapsing.

**Overfitting is unresolved.** 97.5% train vs 69.5% validation. One remediation
attempt failed (§3). Part of the gap may be irreducible given sparse EMDS-7
classes.

**Not a potability test.** DIBaS is Gram-stained clinical cultures; EMDS-7 is
environmental microscopy. Neither dataset characterises drinking water. Every
API response carries this disclaimer.

---

## 5. What comes next

In the order I would actually do them:

1. **Resolve EMDS-7 labels** — the largest single quality win available. Half
   the classes currently cannot be reported as a species to a user.
2. **Fix the blank-frame failure** — a variance/focus pre-check would reject
   empty fields before they reach the classifier. Cheap, and closes the most
   embarrassing failure mode.
3. **Make the OOD check earn its place** — either recalibrate the energy
   threshold against genuine negatives or replace it. Right now it is a safety
   feature that provides no safety.
4. **Per-class quantization gate** — fail the INT8 build when *any* class drops
   more than N points, not just the average.
5. **Revisit overfitting** with a single-variable experiment (mild scale
   augmentation, or a matching eval-time crop so the two pipelines agree).

---

## 6. Reproducing

```bash
pip install -r microorganism-classifier/requirements.txt
cd microorganism-classifier
python -m uvicorn server.app:app --port 8000     # API
cd web && npm install && npm run dev             # UI on :5173
pytest                                           # 78 tests
```

The quantized model is committed, so inference works without training. Raw
datasets are third-party and not redistributed.

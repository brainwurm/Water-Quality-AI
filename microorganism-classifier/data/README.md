# Datasets

Two sources, 74 classes combined. Neither is pip-installable; both need a
manual download.

## Expected layout

```
data/raw/
  EMDS7/                      # as downloaded, detection annotations
    EMDS7/     *.png          # 2365 frames, 2048x1536
    EMDS7xml/  *.xml          # one Pascal-VOC annotation per frame
  EMDS7-crops/                # derived, written by scripts/ingest_emds7.py
    G001/ G002/ ... G041/
      *.png
  DIBaS/
    Acinetobacter.baumanii/   Escherichia.coli/
    Staphylococcus.aureus/    ...
      *.tif
```

DiBaS folder names must match the keys in `knowledge/taxa.json` (minus the
`dibas/` prefix). Any class without an entry resolves to the orange tier rather
than being assumed safe.

## EMDS-7

Environmental Microorganism Dataset, 7th edition — 41 classes of environmental
microorganisms (protozoa, algae, rotifers), 2,365 images, 13,216 labelled
objects. Published at
[figshare](https://figshare.com/articles/dataset/EMDS-7_DataSet/16869571)
alongside the paper by Zhao et al.

**It is a detection dataset, not a classification one.** Roughly half its
frames contain more than one labelled organism, so a single label per frame
would be wrong for about half the data. `scripts/ingest_emds7.py` converts it
into single-organism crops, one per annotated box:

```bash
python scripts/ingest_emds7.py
```

Two filters apply. Boxes labelled `unknown` — about 8,000 of the 13,216 — are
dropped: they mark "an organism is here but we are not saying which", which is
not a class. Boxes whose shorter side is under 32 px are dropped too, because
after resizing to 224 there is no morphology left in them, only upscaling
artifacts. Each surviving box is expanded by 12% before cropping, since a box
drawn tight to the organism cuts off the flagella, cilia, or shell edge that
often separate two species.

### Class names are group codes

EMDS-7 labels its classes `G001`–`G041`. The published code-to-species mapping
is **not distributed with the data**, so the classes stay as group codes rather
than being given invented species names. That means none of them match
`knowledge/taxa.json`, and all 41 resolve to orange — "treat before use" —
which is the correct default for an organism the system cannot describe.

Attaching real names later is a knowledge-base change, not a retraining one:
the model learns label indices, and the mapping from index to name lives in
`data/classes.json` and `knowledge/taxa.json`.

The class distribution is severely long-tailed — the largest class has several
hundred crops and several classes have fewer than five. `stratified_split`
keeps every class present in train, but a class with under ~10 crops cannot
support a meaningful val or test split, and its per-class F1 is noise.

## DiBaS

Digital Images of Bacterial Species — 33 bacterial and yeast species,
Gram-stained light microscopy, 692 images (roughly 20 per species), 2048×1532
TIFFs. Published by the Jagiellonian University / Chair of Microbiology,
Kraków.

```bash
curl -L -o ~/Downloads/dibas-bacterial-colony-dataset.zip \
  https://www.kaggle.com/api/v1/datasets/download/samaarashidaarbi/dibas-bacterial-colony-dataset
```

That mirror needs no Kaggle credentials. It unpacks inconsistently — some
species nest as `X/X/*.tif`, others as `X/*.tif` — and it misspells
*Staphylococcus saprophyticus* as `saprophiticus`. Both are normalised on
ingest; the corrected spelling is what `knowledge/taxa.json` is keyed on.

The per-species count is small, which is why splitting is stratified per class
(`src/data/manifest.py`) — a plain random split empties some species out of
validation entirely.

## Building the manifest

```bash
python scripts/ingest_emds7.py     # EMDS-7 frames -> per-organism crops
python scripts/prepare_data.py     # both sources -> manifest.csv + classes.json
```

Writes `data/manifest.csv` and `data/classes.json`. Images stay where they are;
the manifest only points at them, so re-splitting with a different seed costs
nothing and nothing is duplicated on disk.

Custom paths:

```bash
python scripts/prepare_data.py --emds7 /path/to/EMDS7-crops --dibas /path/to/DIBaS
```

## Working without the real data

```bash
python scripts/make_synthetic.py --per-class 24
python scripts/prepare_data.py
```

This generates procedurally drawn stand-ins with the same class names and
layout, so training, quantization, the API, and the UI all run end to end
before the real downloads land.

They are crude geometric renderings, not simulated microscopy. **Any accuracy
number measured on them is meaningless** — they exist to prove the pipeline
works, and the classes are trivially separable. A run on synthetic data reached
99.4% macro-F1 and fitted a calibration temperature of 0.047, which made the
model report 100% confidence on every input and disabled the abstain path
entirely. Treat any such result as a plumbing check, never as a metric.

## What these datasets are not

Neither is a water-potability dataset. EMDS-7 catalogues environmental
microorganisms, most of them harmless; DiBaS catalogues Gram-stained *clinical
cultures*, not water samples. No model trained on them can certify water as
safe to drink, which is why the risk tier is a documented taxon-to-risk mapping
in `knowledge/taxa.json` rather than a learned output, and why the interface
describes itself as a screening aid throughout.

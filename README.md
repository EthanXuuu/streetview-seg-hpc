# streetview-gvi

Semantic segmentation based street-view indicators for built-environment
research. The library scores street-view images against the 19 Cityscapes
classes, aggregates the pixel fractions into per-view indicators, and computes
the green view index (GVI, the vegetation pixel share) for one or several
camera views per location. This repository contains **methods only**: no
imagery, no sampled locations and no tabular survey data are included or
redistributed. The two CSV files under `examples/` are manifests that point at
synthetic images generated locally at runtime.

## Method

Images are segmented with DeepLabV3+ (ResNet-101 backbone) trained on
Cityscapes and served through gluoncv and Apache MXNet. For each image the
network predicts a label map with Cityscapes ids 0-18, and the indicator set is
the fraction of pixels assigned to each class:

| id | class | id | class | id | class |
|----|-------|----|-------|----|-------|
| 0 | road | 7 | traffic sign | 14 | truck |
| 1 | sidewalk | 8 | vegetation | 15 | bus |
| 2 | building | 9 | terrain | 16 | train |
| 3 | wall | 10 | sky | 17 | motorcycle |
| 4 | fence | 11 | person | 18 | bicycle |
| 5 | pole | 12 | rider | | |
| 6 | traffic light | 13 | car | | |

GVI for a view is the vegetation share (class 8) of the label map. A location
is typically observed from several headings (for example 0, 90, 180 and 270
degrees); the CLI scores each view column separately so downstream analysis can
aggregate or model them as needed.

## Repository layout

```
LICENSE
README.md
THIRD_PARTY_NOTICES.md
requirements.txt            core scientific stack
requirements-seg.txt        optional segmentation extra (MXNet, gluoncv)
requirements-dev.txt        test dependencies
conftest.py                 puts the repository root on sys.path for tests
src/segmentation/seg_index.py   19-class fractions, model loading, inference CLI
src/streetview/gvi_calc.py      green view index, multi-view CLI
examples/make_synthetic.py      synthetic image and mask generator
examples/ale_demo.py            synthetic accumulated-local-effects demo
examples/sample_gvi.csv         manifest for the multi-view CLI
examples/sample_seg.csv         manifest for the segmentation CLI
tests/test_gvi.py               unit tests that need no model
```

## Install

The core package targets Python 3.9 or newer. Segmentation additionally needs
MXNet 1.9.x, whose published wheels support Python 3.8-3.10 only; MXNet is an
archived, end-of-life project, so expect to run the segmentation commands in a
Python 3.8-3.10 environment. The test suite, the synthetic image generator and
the ALE demo do not need MXNet.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt          # numpy, pandas, pillow, matplotlib, scikit-learn
pip install -r requirements-seg.txt      # optional: mxnet==1.9.1, gluoncv==0.10.0
pip install -r requirements-dev.txt      # pytest
```

## Quick start

Generate the synthetic example images and masks (written to
`examples/generated/`, which is gitignored):

```bash
python examples/make_synthetic.py
```

Run the unit tests:

```bash
python -m pytest tests -q
```

Score the synthetic images (both commands below need the segmentation extra):

```bash
python -m src.segmentation.seg_index \
    --input-csv examples/sample_seg.csv \
    --output-csv out/seg.csv \
    --device cpu

python -m src.streetview.gvi_calc \
    --input-csv examples/sample_gvi.csv \
    --path-columns fn0,fn90,fn180,fn270 \
    --output-csv out/gvi.csv \
    --device cpu
```

Run the accumulated-local-effects demo on synthetic data:

```bash
python examples/ale_demo.py
```

## Input CSV formats

**Segmentation CLI** (`src.segmentation.seg_index`):

- `--input-csv`: a CSV with one image path per row.
- `--path-column` (default `path`): the column holding the image path.
- Output: `file` plus the 19 indicator columns `vroad`, `vsidewalk`,
  `vbuilding`, `vwall`, `vfence`, `vpole`, `vtraffic_light`,
  `vtraffic_sign`, `vvegetation`, `vterrain`, `vsky`, `vperson`, `vrider`,
  `vcar`, `vtruck`, `vbus`, `vtrain`, `vmotorcycle`, `vbicycle`. Rows with a
  missing or nonexistent path get NA in every indicator column and a warning on
  stderr.

**GVI CLI** (`src.streetview.gvi_calc`):

- `--input-csv`: a CSV with one image path per view column.
- `--path-columns` (default `fn0,fn90,fn180,fn270`): comma-separated path
  columns, in the order the views were captured.
- Output: `row` (0-based input row) plus one column per view named
  `gvi_<column>`, for example `gvi_fn0`. Input columns, including any private
  fields, are never echoed into the output.

## Data policy

This repository deliberately excludes all study data: no survey records, no
location coordinates, no individual identifiers and no health variables. No
web crawling or proxy tooling is included. No street-view imagery is
redistributed; the example PNG files are synthetic and produced locally by
`examples/make_synthetic.py`. Users are responsible for complying with the
terms of service and licences of whatever imagery they score with these tools.

## Third-party attribution

No third-party source code is vendored; everything is installed through pip.
DeepLabV3+, gluoncv, MXNet, Cityscapes and the scientific Python stack carry
their own licences and attribution requirements. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

## License

The code in this repository is released under the MIT License; see
[LICENSE](LICENSE).

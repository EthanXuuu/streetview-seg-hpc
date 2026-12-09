# streetview-seg-hpc

Batch street-view segmentation on a Slurm cluster, with GPU/CPU execution and
throughput measurement so job time and shard counts can be estimated from
benchmarks. The pipeline that runs on the cluster scores images against the 19
Cityscapes classes with DeepLabV3+ (ResNet-101), then turns the label maps into
per-view class fractions and derived indicators (the green view index is one of
them). This repository contains **methods only**: no imagery, no sampled
locations and no tabular survey data are included or redistributed. The CSV
files under `examples/` are manifests that point at synthetic images generated
locally at runtime.

## Method

Images are segmented with DeepLabV3+ (ResNet-101 backbone) trained on
Cityscapes and served through gluoncv and Apache MXNet. For each image the
network predicts a label map with Cityscapes ids 0-18, and the per-view
indicator set is the fraction of pixels assigned to each class:

| id | class | id | class | id | class |
|----|-------|----|-------|----|-------|
| 0 | road | 7 | traffic sign | 14 | truck |
| 1 | sidewalk | 8 | vegetation | 15 | bus |
| 2 | building | 9 | terrain | 16 | train |
| 3 | wall | 10 | sky | 17 | motorcycle |
| 4 | fence | 11 | person | 18 | bicycle |
| 5 | pole | 12 | rider | | |
| 6 | traffic light | 13 | car | | |

The green view index is one such indicator: the vegetation share (class 8) of
the label map. A location is typically observed from several headings (for
example 0, 90, 180 and 270 degrees); the CLI scores each view column separately
so downstream analysis can aggregate or model them as needed. For cluster runs,
`hpc/run_segmentation.slurm` wraps the segmentation CLI in a single-GPU Slurm
job and `bench_seg.py` reports throughput so job time and shard counts can be
estimated from measurements.

## Repository layout

```
LICENSE
README.md
hpc/run_segmentation.slurm      sanitized single-GPU Slurm job
bench_seg.py                    throughput measurement (gluoncv or stub backend)
THIRD_PARTY_NOTICES.md
requirements.txt            core stack (numpy, pandas, pillow)
requirements-seg.txt        optional segmentation extra (MXNet, gluoncv)
requirements-dev.txt        test dependencies
conftest.py                 puts the repository root on sys.path for tests
src/segmentation/seg_index.py   19-class fractions, model loading, inference CLI
src/streetview/indicators.py    per-view indicators, multi-view CLI
examples/make_synthetic.py      synthetic image and mask generator
examples/sample_views.csv       manifest for the multi-view CLI
examples/sample_seg.csv         manifest for the segmentation CLI
docs/hpc.md                     HPC rationale, sharding and monitoring guide
tests/test_indicators.py        indicator unit tests, no model needed
tests/test_bench.py             stub-backend benchmark test, no model needed
```

## Install

The core package targets Python 3.9 or newer. Segmentation additionally needs
MXNet 1.9.x, whose published wheels support Python 3.8-3.10 only; MXNet is an
archived, end-of-life project, so expect to run the segmentation commands in a
Python 3.8-3.10 environment. The tests, the synthetic image generator and the
stub benchmark do not need MXNet.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt          # numpy, pandas, pillow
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

python -m src.streetview.indicators \
    --input-csv examples/sample_views.csv \
    --path-columns fn0,fn90,fn180,fn270 \
    --output-csv out/indicators.csv \
    --device cpu
```

Measure throughput. The stub backend needs no deep-learning stack and checks
the timing pipeline; the gluoncv backend runs the real model:

```bash
python bench_seg.py --backend stub --n 5 --size 128
python bench_seg.py --n 20 --size 512 --device gpu --per-image-csv bench_images.csv
```

## Run on an HPC cluster

Submit the pipeline as a single-GPU Slurm job from the repository root:

```bash
sbatch hpc/run_segmentation.slurm <input.csv> <output.csv>
```

To scale, split the manifest into N shards and submit one array element per
shard, so each shard gets its own GPU. Size each element from the measured
`images_per_s` in `bench_seg.py`: divide the shard size by that rate, then add
the 25-30% startup and model-load margin to estimate per-shard wall time. The
Slurm file is a sanitized template (partition, module and environment names are
placeholders), and the input manifest must be readable from the compute node. See
[docs/hpc.md](docs/hpc.md) for the full rationale, monitoring and output
merging.

## Input CSV formats

**Segmentation CLI** (`src.segmentation.seg_index`, also used by `bench_seg.py`
and the Slurm job):

- `--input-csv`: a CSV with one image path per row.
- `--path-column` (default `path`): the column holding the image path.
- Output: `file` plus the 19 indicator columns `vroad`, `vsidewalk`,
  `vbuilding`, `vwall`, `vfence`, `vpole`, `vtraffic_light`,
  `vtraffic_sign`, `vvegetation`, `vterrain`, `vsky`, `vperson`, `vrider`,
  `vcar`, `vtruck`, `vbus`, `vtrain`, `vmotorcycle`, `vbicycle`. Rows with a
  missing or nonexistent path get NA in every indicator column and a warning on
  stderr, so one bad path does not abort a long job.

**Indicator CLI** (`src.streetview.indicators`):

- `--input-csv`: a CSV with one image path per view column.
- `--path-columns` (default `fn0,fn90,fn180,fn270`): comma-separated path
  columns, in the order the views were captured.
- Output: `row` (0-based input row) plus one column per view named
  `veg_<column>`, for example `veg_fn0`, holding the vegetation share of that
  view. Input columns, including any private fields, are never echoed into the
  output.

**Benchmark** (`bench_seg.py`):

- Summary CSV columns: `n`, `backend`, `device`, `warmup`, `mean_seconds`,
  `median_seconds`, `p95_seconds`, `images_per_s`.
- Optional per-image CSV columns: `image`, `backend`, `device`, `seconds`
  (warmup runs excluded).

## Data policy

This repository deliberately excludes all study data: no survey records, no
location coordinates, no individual identifiers and no health variables. No
web crawling or proxy tooling is included. No street-view imagery is
redistributed; the example PNG files are synthetic and produced locally by
`examples/make_synthetic.py`. Users are responsible for complying with the
terms of service and licences of whatever imagery they score with these tools.

## Third-party attribution

No third-party source code is vendored; everything is installed through pip.
DeepLabV3+, gluoncv, MXNet, Cityscapes and the core Python stack carry their own
licences and attribution requirements. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

## License

The code in this repository is released under the MIT License; see
[LICENSE](LICENSE).

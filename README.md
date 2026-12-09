# streetview-seg-hpc

Batch street-view semantic segmentation using Cityscapes-pretrained DeepLabV3
(ResNet-101), runnable on a single machine or sharded across a Slurm cluster
(GPU/CPU). The pipeline computes per-image pixel fractions across all 19
Cityscapes classes (`seg_index`), extracts multi-heading green view
(vegetation) shares per location (`indicators`), and includes `bench_seg.py` to
measure per-node throughput before sizing Slurm array jobs.

This repository contains **methods only**: no imagery, no sampled locations
and no tabular survey data are included or redistributed. The CSV files under
`examples/` are manifests that point at synthetic images generated locally at
runtime.

## Method

Images are segmented with DeepLabV3 (ResNet-101 backbone) trained on Cityscapes
and served through gluoncv and Apache MXNet. For each image the network
predicts a label map with Cityscapes `trainId` values 0-18, and the per-view
indicator set is the fraction of pixels assigned to each class:

| trainId | class | trainId | class | trainId | class |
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
`hpc/run_segmentation.slurm` wraps the segmentation CLI in a single-node Slurm
job (GPU by default).

## Repository layout

```
LICENSE
README.md
hpc/run_segmentation.slurm      sanitized Slurm job (GPU by default)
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
archived, end-of-life project, so run the segmentation commands in a Python
3.8-3.10 environment. The tests, the synthetic image generator and the stub
benchmark do not need MXNet.

Core stack and tests (no MXNet):

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt          # numpy, pandas, pillow
pip install -r requirements-dev.txt      # pytest
python -m pytest tests -q
```

### Segmentation platforms

MXNet 1.9.1 ships CPU wheels for Linux x86_64, Linux aarch64 and Intel macOS,
and GPU wheels for Linux x86_64 only:

| OS / arch | CPU (`mxnet==1.9.1`) | GPU (`mxnet-cuXXX==1.9.1`) |
|---|---|---|
| Linux x86_64 | yes, `manylinux2014_x86_64` | yes, `manylinux2014_x86_64` |
| Linux aarch64 | yes, `manylinux2014_aarch64` | no wheel |
| macOS x86_64 | yes, `macosx_10_13_x86_64` | no wheel |
| macOS arm64 | no native wheel | no wheel |
| Windows | no wheel on PyPI | no wheel |

There is no native Apple Silicon (arm64) wheel. On an M-series Mac, run the
x86_64 wheel under Rosetta 2 (with an x86_64 Python) or use a Linux
container/VM; the tests and the stub benchmark still run natively on macOS
arm64 because they do not import MXNet.

On Linux x86_64, `libmxnet.so` in `mxnet==1.9.1` links against
`libgfortran.so.3`, `libgomp.so.1` and `libopenblas.so.0` (whereas MXNet's PyPI
page mentions only `libquadmath0`). Current Debian/Ubuntu releases ship
`libgfortran.so.5` instead, so native installs on modern distributions fail at
import time.

For modern Linux hosts, use a legacy container userland that still provides
`libgfortran3` (such as `ubuntu:18.04`) with Python 3.9. Reference container
setup (derived from wheel/package metadata; not executed in this repo):

```bash
docker run --rm -it -v "$PWD":/work -w /work ubuntu:18.04 bash
apt-get update && apt-get install -y ca-certificates wget bzip2 \
    libgfortran3 libgomp1 libopenblas-base
wget -q https://repo.anaconda.com/miniconda/Miniconda3-py39_4.12.0-Linux-x86_64.sh
bash Miniconda3-py39_4.12.0-Linux-x86_64.sh -b -p /opt/conda
/opt/conda/bin/python -m pip install -r requirements.txt \
    mxnet==1.9.1 gluoncv==0.10.0 "numpy<1.24"
/opt/conda/bin/python -c "import mxnet"
```

Segmentation extra on CPU. `requirements-seg.txt` installs `mxnet==1.9.1` and
pins `numpy<1.24`, because numpy 1.24 removed `np.bool`, which MXNet 1.9.1
still uses:

```bash
pip install -r requirements.txt -r requirements-seg.txt
```

Segmentation extra on GPU. Install the MXNet wheel that matches the cluster's
CUDA toolkit (instead of the CPU wheel), then gluoncv and the numpy pin:

```bash
pip install -r requirements.txt
pip install mxnet-cu112==1.9.1 gluoncv==0.10.0 "numpy<1.24"   # cu112: match your CUDA
```

Check that MXNet imports before committing to a long job:

```bash
python -c "import mxnet"
```

If `import mxnet` fails with `libgfortran.so.3: cannot open shared object
file`, the Linux runtime libraries above are missing; an `incompatible
architecture (arm64)` error indicates native arm64 Python on macOS instead of
an x86_64 Rosetta environment.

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

Submit the pipeline as a single-node Slurm job from the repository root. The
header requests the GPU partition `gpu` (a placeholder) and `--gres=gpu:1`, so
the GPU run just adds the `gpu` device argument:

```bash
sbatch hpc/run_segmentation.slurm examples/sample_seg.csv out/seg.csv gpu
```

For a CPU run, override the partition and clear the GPU request on the command
line (replace `cpu` in `PART=cpu` with your cluster's CPU partition):

```bash
PART=cpu; sbatch --partition="$PART" --gres=none \
    hpc/run_segmentation.slurm examples/sample_seg.csv out/seg.csv cpu
```

The trailing `cpu` argument runs the CLI with `--device cpu`.

To scale, split the manifest into N shards and submit one array element per
shard, so each element gets its own node or GPU. The template detects
`SLURM_ARRAY_TASK_ID` and maps it to `manifest.shardNN.csv` and
`seg.shardNN.csv` (see [docs/hpc.md](docs/hpc.md) for the split and merge
scripts):

```bash
sbatch --array=0-3 hpc/run_segmentation.slurm manifest.csv seg.csv gpu
```

`hpc/run_segmentation.slurm` is a sanitized template (partition, module and
environment names are placeholders), and input paths must be reachable from
compute nodes. See [docs/hpc.md](docs/hpc.md) for wall-time sizing from
`bench_seg.py`, shard splitting/merging and job monitoring.

## Input CSV formats

**Segmentation CLI** (`src.segmentation.seg_index`, also used by `bench_seg.py`
and the Slurm job):

- `--input-csv`: a CSV with one image path per row.
- `--path-column` (default `path`): the column holding the image path.
- `--id-column` (optional): an input column copied verbatim into the output,
  for example a row id carried through sharded runs so the merged output can be
  re-sorted into the original order.
- Output: `file` (plus the `--id-column` value when set) and the 19 indicator
  columns `vroad`, `vsidewalk`, `vbuilding`, `vwall`, `vfence`, `vpole`,
  `vtraffic_light`, `vtraffic_sign`, `vvegetation`, `vterrain`, `vsky`,
  `vperson`, `vrider`, `vcar`, `vtruck`, `vbus`, `vtrain`, `vmotorcycle`,
  `vbicycle`.
- Failure behaviour: a row whose path is empty, NA or points at a nonexistent
  file gets NA in every indicator column plus a warning on stderr, and does not
  abort the run. The model loads lazily on the first usable path, so a manifest
  whose rows are all missing never loads it. A manifest with only a header
  writes a header-only output and exits 0. A path that exists but that MXNet
  cannot decode raises and aborts the whole run with a traceback, so check image
  formats before a long job.

**Indicator CLI** (`src.streetview.indicators`):

- `--input-csv`: a CSV with one image path per view column.
- `--path-columns` (default `fn0,fn90,fn180,fn270`): comma-separated path
  columns, in the order the views were captured.
- Output: `row` (0-based input row) plus one column per view named
  `veg_<column>`, for example `veg_fn0`, holding the vegetation share of that
  view. Input columns, including any private fields, are never echoed into the
  output.
- Failure behaviour: a missing, empty or nonexistent path yields NA for that
  view; an existing file that MXNet cannot decode aborts the run.

**Benchmark** (`bench_seg.py`):

- Summary CSV columns: `n`, `backend`, `device`, `warmup`, `mean_seconds`,
  `median_seconds`, `p95_seconds`, `images_per_s`.
- Optional per-image CSV columns: `image`, `backend`, `device`, `seconds`
  (warmup runs excluded).

## Data policy

This repository deliberately excludes all study data: no survey records, no
location coordinates, no individual identifiers and no health variables. No
image-collection or web-crawling tooling is included. No street-view imagery is
redistributed; the example PNG files are synthetic and produced locally by
`examples/make_synthetic.py`. Users are responsible for complying with the
terms of service and licences of whatever imagery they score with these tools.

## Third-party attribution

No third-party source code is vendored; everything is installed through pip.
DeepLabV3, gluoncv, MXNet, Cityscapes and the core Python stack carry their own
licences and attribution requirements. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

## License

The code in this repository is released under the MIT License; see
[LICENSE](LICENSE).

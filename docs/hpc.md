# Running batch segmentation on Slurm

This note explains how `hpc/run_segmentation.slurm` runs the 19-class
segmentation CLI at scale, how to size the resource request, and how to spread
a large manifest over several jobs. Slurm is optional: the same CLI runs on one
machine without a scheduler.

## What the job does

The job loads the DeepLabV3 model once, then walks the input CSV and writes one
row of class fractions per image:

```bash
python -m src.segmentation.seg_index \
    --input-csv manifest.csv \
    --path-column path \
    --output-csv seg.csv \
    --device gpu
```

`sbatch` takes the input manifest, the output CSV and the device (`gpu` or
`cpu`); see the header of `hpc/run_segmentation.slurm`. The model loads lazily
on the first usable path, so a manifest whose rows are all missing or
nonexistent never loads it: those rows become all-NA output rows with a warning
on stderr, and a manifest with only a header writes a header-only CSV and exits
0. A path that exists but cannot be decoded raises and aborts the job.

## Sizing the resource request

The header values are starting points to tune, not measured recommendations; no
node-level benchmarks ship with this repository. Measure on the target node
class before committing a large run:

```bash
python bench_seg.py --n 100 --size 512 --device gpu --per-image-csv bench_nodes.csv
```

Synthetic images under-report JPEG decode cost, so repeat with `--image-dir`
pointing at a sample of real frames from your own source for a realistic number.

- **1 GPU per job.** The job runs as a single task, so it uses one GPU. Whether
  that one GPU is already the bottleneck depends on the node; use the benchmark
  to decide if more GPUs per node would help.
- **4 CPUs per job.** Image decode and the `test_transform` preprocessing step
  run on the CPU. At the pinned gluoncv 0.10.0, `test_transform` converts the
  image to a tensor, normalises it and moves it to the device; it does not
  resize. Four cores is a starting point; raise it if the benchmark with real
  images shows the GPU starved on I/O.
- **Memory and time.** Estimate wall time from the measured rate:
  `wall_seconds ~ n_images * mean_seconds`, then add a 25-30% startup and
  model-load margin as a rule of thumb. `bench_seg.py` times the whole inference
  call per image, so the measurement includes image decode, `test_transform`
  preprocessing, the forward pass, and the argmax plus copy of the label map to
  a NumPy array; it excludes process startup, model loading and CSV writing, so
  the margin covers those. `--mem=32G` is a starting value for the model plus a
  handful of decoded images with headroom; lower it if your cluster charges by
  memory. Re-run `bench_seg.py` on the target node class before choosing
  `--time`.

## Environment modes

Two options are supported by the project's requirements files. Both need a
Python 3.8-3.10 interpreter, because MXNet 1.9.x publishes no wheels beyond
3.10 and MXNet itself is archived and end-of-life.

- **module + conda** as in the Slurm script: load a conda module
  (`module load miniconda3` on many clusters) and activate an environment.
- **venv**: create a virtual environment on shared storage, activate it in the
  job script instead of the module lines, and keep it outside the repository.

Install the segmentation extra for the node's device:

- **CPU nodes:** `pip install -r requirements.txt -r requirements-seg.txt`. This
  installs `mxnet==1.9.1` and pins `numpy<1.24` because MXNet 1.9.1 uses
  `np.bool`, which numpy 1.24 removed.
- **GPU nodes:** install the MXNet wheel that matches the node's CUDA toolkit
  instead of the CPU wheel, for example
  `pip install mxnet-cu112==1.9.1 gluoncv==0.10.0 "numpy<1.24"` (swap `cu112`
  for the `cu` build that matches your cluster).

The test suite and the stub benchmark (`bench_seg.py --backend stub`) need none
of this and run on any supported Python with the core stack.

## Scaling to many images or samples

The CLI is a plain loop, so split the manifest into shards and run one job per
shard. Add an `_input_row` column before splitting so each row keeps its
original position; the job copies it through and the merge restores the order.

```bash
python - <<'PY'
import pandas as pd

frame = pd.read_csv("manifest.csv")
frame.insert(0, "_input_row", range(len(frame)))
shards = 4
for i in range(shards):
    frame.iloc[i::shards].to_csv(f"manifest.shard{i:02d}.csv", index=False)
PY
```

The round robin (`iloc[i::shards]`) interleaves rows across the shards, so the
shard files are not in manifest order; `_input_row` is what lets the merge put
them back.

Submit one array element per shard. The job script maps `SLURM_ARRAY_TASK_ID`
to `manifest.shardNN.csv` and `seg.shardNN.csv`, and passes `--id-column
_input_row` so the id survives into the output:

```bash
sbatch --array=0-3 hpc/run_segmentation.slurm manifest.csv seg.csv gpu
```

Each element requests its own GPU, so four elements run as four concurrent
single-GPU workers. To run a shard by hand instead, add `--id-column
_input_row`:

```bash
python -m src.segmentation.seg_index \
    --input-csv manifest.shard00.csv \
    --path-column path \
    --id-column _input_row \
    --output-csv seg.shard00.csv \
    --device gpu
```

Merge the shard outputs, then sort by `_input_row` and check the row count and
uniqueness:

```bash
python - <<'PY'
import glob
import pandas as pd

frames = [pd.read_csv(path) for path in sorted(glob.glob("seg.shard*.csv"))]
merged = pd.concat(frames, ignore_index=True)
merged = merged.sort_values("_input_row").reset_index(drop=True)
expected = len(pd.read_csv("manifest.csv"))
assert len(merged) == expected, (len(merged), expected)
assert merged["_input_row"].is_unique, "duplicate _input_row values"
merged.drop(columns="_input_row").to_csv("seg_merged.csv", index=False)
PY
```

If the manifests point at image paths on node-local disks, stage inputs on
scratch first: copy manifests and image trees to the scratch filesystem, point
`--input-csv` at the staged manifest, write `--output-csv` to scratch, and copy
only the small result CSVs back to home when the array finishes.

## Monitoring and checking throughput

- `squeue -u "$USER"` for queue state, `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS`
  for completed resources.
- Compare the job's effective rate with a `bench_seg.py` run on the same node
  class: total images divided by elapsed wall time is the reference check. A
  large gap usually means slow storage, too few CPUs, or a first-image model
  download on a node without a warm cache. `bench_seg.py` excludes process
  startup and model loading (though it does include decode and preprocessing),
  so subtract the startup and model-load margin before comparing.
- For a subset run, `--per-image-csv` records one timing per image; a heavy
  tail points at a few oversized inputs or a cold storage tier.
- Watch the job's stderr file (`seg-<jobid>.err`): missing or nonexistent image
  paths are reported there as warnings and produce all-NA output rows without
  failing the job. An existing file that cannot be decoded aborts the job, so
  its traceback appears there too.

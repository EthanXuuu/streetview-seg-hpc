# Running batch segmentation on Slurm

This note explains how `hpc/run_segmentation.slurm` runs the 19-class
segmentation CLI at scale, how the resource request was sized, and how to
spread a large manifest over several GPU jobs.

## What the job does

The job loads the DeepLabV3+ model once, then walks the input CSV and writes
one row of class fractions per image:

```bash
python -m src.segmentation.seg_index \
    --input-csv "$INPUT_CSV" \
    --path-column path \
    --output-csv "$OUTPUT_CSV" \
    --device gpu
```

`sbatch` takes two arguments, the input manifest and the output CSV. The
model is loaded lazily, so a mistaken path or an empty manifest fails fast
without touching the GPU.

## Why this shape of resource request

- **1 GPU.** The model is a ResNet-101 DeepLabV3+ network; one GPU is enough
  to saturate it at a small batch size, and a second GPU would idle because the
  job is launched as a single task. One GPU per job also keeps scheduling
  granularity fine on shared partitions.
- **4 CPUs.** The GPU is often waiting on image decode and the
  `test_transform` resize/normalise step. Four cores keep that pipeline fed;
  more helps only when reading very large JPEGs from slow storage.
- **Memory and time.** Estimate the wall clock from a benchmark:
  `wall_seconds ~ n_images * mean_seconds`, then add 25-30% for startup,
  model loading and I/O jitter. `--mem=32G` covers the model plus a handful of
  decoded images with headroom; lower it if your cluster charges by memory.
  Re-run `bench_seg.py` on the target node class before choosing `--time`.

Measure on the actual node type, for example:

```bash
python bench_seg.py --n 100 --size 512 --device gpu --per-image-csv bench_nodes.csv
```

Synthetic images under-report JPEG decode cost, so repeat with
`--image-dir` pointing at a small sample of real frames from your own source
when you need a realistic number.

## Environment modes

Two options are supported by the project's requirements files:

- **module + conda** as in the Slurm script: load a conda module
  (`module load miniconda3` on many clusters) and activate an environment
  created with `pip install -r requirements.txt -r requirements-seg.txt`.
- **venv**: create a virtual environment on shared storage, activate it in the
  job script instead of the module lines, and keep it outside the repository.

MXNet 1.9.x publishes wheels for Python 3.8-3.10 only, and MXNet is archived
and end-of-life, so pin the environment to a supported interpreter. The test
suite and the stub benchmark do not need MXNet and can run anywhere.

## Scaling to many images or samples

The CLI is a plain loop, so the simplest way to use a whole node allocation is
to split the manifest into shards and run one job per shard.

Pre-shard the input CSV (order-preserving round robin):

```bash
python - <<'PY'
import pandas as pd

frame = pd.read_csv("manifest.csv")
shards = 10
for i in range(shards):
    frame.iloc[i::shards].to_csv(f"manifest.shard{i:02d}.csv", index=False)
PY
```

Add a Slurm array to a copy of the job script:

```bash
#SBATCH --array=0-9
SHARD=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")
INPUT_CSV="manifest.shard${SHARD}.csv"
OUTPUT_CSV="seg.shard${SHARD}.csv"
```

Each array element then requests its own GPU, so with ten elements you get ten
concurrent single-GPU workers. An alternative for small jobs is a loop inside a
single allocation, but that serialises the work and leaves the remaining GPUs
idle.

Merge the shard outputs afterwards:

```bash
python - <<'PY'
import glob
import pandas as pd

frames = [pd.read_csv(path) for path in sorted(glob.glob("seg.shard*.csv"))]
pd.concat(frames, ignore_index=True).to_csv("seg_merged.csv", index=False)
PY
```

If the manifests point at image paths on node-local disks, stage inputs on
scratch first: copy manifests and image trees to the scratch filesystem, point
`--input-csv` at the staged manifest, write `--output-csv` to scratch, and copy
only the small result CSVs back to home when the array finishes.

## Monitoring and checking throughput

- `squeue -u "$USER"` for queue state, `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS`
  for completed resources.
- Compare the job's effective rate with `bench_seg.py`: total images divided by
  elapsed time should be within roughly 20% of the benchmark rate. A large gap
  usually means slow storage, too few CPUs, or a first-image model download on
  a node without a warm cache.
- For a subset run, `--per-image-csv` records one timing per image; a heavy
  tail points at a few oversized inputs or a cold storage tier.
- Watch the job's stderr file (`seg-<jobid>.err`): missing or unreadable image
  paths are reported there as warnings and produce all-NA output rows rather
  than failing the job.

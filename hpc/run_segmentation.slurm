#!/bin/bash
#
# Batch segmentation on one GPU with Slurm.
#
# Submit from the repository root:
#   sbatch hpc/run_segmentation.slurm <input-csv> <output-csv>
#
# Partition, module and conda environment names are placeholders; adapt them to
# your cluster. Resource sizes assume a benchmark measured with bench_seg.py
# (see docs/hpc.md).

#SBATCH --job-name=seg
#SBATCH --partition=dgx2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=seg-%j.out
#SBATCH --error=seg-%j.err

set -euo pipefail

INPUT_CSV="${1:?usage: sbatch hpc/run_segmentation.slurm <input-csv> <output-csv>}"
OUTPUT_CSV="${2:?usage: sbatch hpc/run_segmentation.slurm <input-csv> <output-csv>}"

# Adapt the module name if your cluster exposes conda under a different module.
module load miniconda3
# Adapt the environment name; MXNet 1.9.x requires Python 3.8-3.10.
source activate cv

cd "${SLURM_SUBMIT_DIR:-$PWD}"

python -m src.segmentation.seg_index \
    --input-csv "$INPUT_CSV" \
    --path-column path \
    --output-csv "$OUTPUT_CSV" \
    --device gpu

# CPU-only variant: submit with overrides instead of editing this file, e.g.
#   sbatch --partition=cpu --gres=none hpc/run_segmentation.slurm in.csv out.csv
# and run the CLI with --device cpu. The equivalent header would drop
# `#SBATCH --gres=gpu:1`, request a CPU partition, and keep --cpus-per-task=4
# or raise it to match the number of decode workers you want.

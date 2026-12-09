#!/bin/bash
#
# Batch segmentation on one node with Slurm, on a GPU or CPU.
#
# Submit from the repository root. The trailing argument selects the device
# (gpu by default, or cpu).
#
# GPU job: the header below requests a GPU partition and one GPU.
#   sbatch hpc/run_segmentation.slurm examples/sample_seg.csv out/seg.csv gpu
#   header: #SBATCH --partition=dgx2   plus   #SBATCH --gres=gpu:1
#
# CPU job: override the GPU request on the command line with a CPU partition and
# --gres=none; the body then runs the CLI with --device cpu. Pass the partition
# through a variable: a literal <cpu-partition> in a sbatch line would be parsed
# as shell input redirection.
#   PART=cpu; sbatch --partition="$PART" --gres=none \
#       hpc/run_segmentation.slurm examples/sample_seg.csv out/seg.csv cpu
#   header: --partition is overridden and --gres is dropped; --cpus-per-task=4
#           is a starting value.
#
# Array job over pre-split shards (see docs/hpc.md), one element per shard:
#   sbatch --array=0-3 hpc/run_segmentation.slurm manifest.csv seg.csv gpu
#
# Partition, module and conda environment names are placeholders; adapt them to
# your cluster. Resource sizes are starting points, not measured values: run
# bench_seg.py on the target node class before choosing --time and --mem (see
# docs/hpc.md).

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

INPUT_CSV="${1:?usage: sbatch hpc/run_segmentation.slurm INPUT_CSV OUTPUT_CSV [cpu|gpu]}"
OUTPUT_CSV="${2:?usage: sbatch hpc/run_segmentation.slurm INPUT_CSV OUTPUT_CSV [cpu|gpu]}"
DEVICE="${3:-gpu}"

# In an array job each element handles one pre-split shard. The shard suffix is
# the zero-padded array task id and matches the names written by docs/hpc.md
# (manifest.shard00.csv ... and seg.shard00.csv ...). Each shard carries an
# _input_row column so the merged output can be re-sorted to the original order.
id_args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    SHARD=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")
    INPUT_CSV="${INPUT_CSV%.csv}.shard${SHARD}.csv"
    OUTPUT_CSV="${OUTPUT_CSV%.csv}.shard${SHARD}.csv"
    id_args+=(--id-column _input_row)
fi

# Adapt the module name if your cluster exposes conda under a different module.
module load miniconda3
# Adapt the environment name; MXNet 1.9.x requires Python 3.8-3.10.
source activate cv

cd "${SLURM_SUBMIT_DIR:-$PWD}"

python -m src.segmentation.seg_index \
    --input-csv "$INPUT_CSV" \
    --path-column path \
    --output-csv "$OUTPUT_CSV" \
    --device "$DEVICE" \
    ${id_args[@]+"${id_args[@]}"}

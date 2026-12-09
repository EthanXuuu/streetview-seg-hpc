"""Throughput benchmark for the street-view segmentation pipeline.

Two backends are available:

* ``gluoncv`` loads the real DeepLabV3 (ResNet-101, Cityscapes) model once,
  then times one inference call per image. The timed block wraps the whole
  call: image decode, ``test_transform`` preprocessing (tensor conversion,
  normalisation and device move, not resize), the forward pass, and the argmax
  plus copy of the label map to a NumPy array. Process startup, model loading
  and CSV writing are outside the timer. It needs the optional segmentation
  extra (MXNet + gluoncv).
* ``stub`` replaces the model with a deterministic random label map. It needs
  no deep-learning stack and exercises the same timing and CSV pipeline, so it
  is a pipeline test rather than a real-model benchmark.

Images are read from ``--image-dir`` when given; otherwise square synthetic
images of ``--size`` pixels are generated in a temporary directory.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.segmentation.seg_index import load_model, predict_mask

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")
SUMMARY_COLUMNS = (
    "n",
    "backend",
    "device",
    "warmup",
    "mean_seconds",
    "median_seconds",
    "p95_seconds",
    "images_per_s",
)
PER_IMAGE_COLUMNS = ("image", "backend", "device", "seconds")


def _synthetic_image(size: int, seed: int, index: int) -> np.ndarray:
    """Return one deterministic RGB gradient with light noise."""
    rng = np.random.default_rng(seed * 1000 + index)
    tint = rng.integers(64, 256, 3).astype(float)
    gradient = np.linspace(0.0, 255.0, size)
    image = gradient[None, :, None] * (tint[None, None, :] / 255.0)
    image = image + gradient[:, None, None] * 0.15
    noise = rng.integers(0, 16, (size, size, 3), dtype=np.uint8)
    return np.clip(image + noise, 0.0, 255.0).astype(np.uint8)


def _prepare_images(args):
    """Return ``(paths, temp_dir)``; ``temp_dir`` is None when not created."""
    if args.image_dir:
        root = Path(args.image_dir)
        if not root.is_dir():
            raise SystemExit(f"error: image directory not found: {root}")
        paths = sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if len(paths) < args.n:
            raise SystemExit(
                f"error: {root} contains {len(paths)} usable images, need {args.n}"
            )
        return paths[: args.n], None

    directory = Path(tempfile.mkdtemp(prefix="bench-seg-"))
    paths = []
    for i in range(args.n):
        path = directory / f"image{i}.png"
        Image.fromarray(_synthetic_image(args.size, args.seed, i), mode="RGB").save(path)
        paths.append(path)
    return paths, directory


def _write(frame: pd.DataFrame, path: str) -> None:
    target = Path(path)
    if target.parent and str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure segmentation throughput (images per second)."
    )
    parser.add_argument("--n", type=int, default=20, help="number of timed images")
    parser.add_argument(
        "--size", type=int, default=512, help="side length of synthetic square images"
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "gpu"), default="auto", help="inference device"
    )
    parser.add_argument(
        "--backend",
        choices=("gluoncv", "stub"),
        default="gluoncv",
        help="gluoncv runs the real model; stub is a pipeline test",
    )
    parser.add_argument("--warmup", type=int, default=2, help="untimed warmup predictions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-csv", default="bench_results.csv", help="summary CSV path"
    )
    parser.add_argument(
        "--per-image-csv", default=None, help="optional per-image timing CSV path"
    )
    parser.add_argument(
        "--image-dir", default=None, help="directory of real images to benchmark"
    )
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be at least 1")
    if args.size < 8:
        parser.error("--size must be at least 8")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")

    paths, temp_dir = _prepare_images(args)
    try:
        if args.backend == "gluoncv":
            try:
                model, ctx = load_model(args.device)
            except ImportError:
                print(
                    "error: the gluoncv backend needs mxnet and gluoncv; "
                    "install them with `pip install -r requirements-seg.txt`",
                    file=sys.stderr,
                )
                return 1

            def predictor(path):
                return predict_mask(model, ctx, str(path))

        else:
            calls = {"count": 0}

            def predictor(path):
                with Image.open(path) as image:
                    width, height = image.size
                rng = np.random.default_rng(args.seed + calls["count"])
                calls["count"] += 1
                return rng.integers(0, 19, (height, width))

        for i in range(args.warmup):
            predictor(paths[i % len(paths)])

        seconds = []
        records = []
        for path in paths:
            start = time.perf_counter()
            predictor(path)
            elapsed = time.perf_counter() - start
            seconds.append(elapsed)
            records.append(
                {
                    "image": str(path),
                    "backend": args.backend,
                    "device": args.device,
                    "seconds": elapsed,
                }
            )

        total = float(np.sum(seconds))
        summary = pd.DataFrame(
            [
                {
                    "n": args.n,
                    "backend": args.backend,
                    "device": args.device,
                    "warmup": args.warmup,
                    "mean_seconds": float(np.mean(seconds)),
                    "median_seconds": float(np.median(seconds)),
                    "p95_seconds": float(np.percentile(seconds, 95)),
                    "images_per_s": args.n / total if total > 0 else float("nan"),
                }
            ],
            columns=list(SUMMARY_COLUMNS),
        )
        _write(summary, args.output_csv)
        if args.per_image_csv:
            _write(pd.DataFrame(records, columns=list(PER_IMAGE_COLUMNS)), args.per_image_csv)
        print(summary.to_string(index=False))
        return 0
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

"""19-class Cityscapes semantic segmentation indices for street-view images.

Requires the optional segmentation extra (MXNet + gluoncv). The mxnet and
gluoncv imports are deferred so that ``--help`` and CSVs without usable
images work in an environment where those packages are not installed.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable

import numpy as np
import pandas as pd

CITYSCAPES_CLASSES = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)

FRACTION_COLUMNS = tuple("v" + name.replace(" ", "_") for name in CITYSCAPES_CLASSES)


def class_fractions(mask: Iterable) -> dict:
    """Return the pixel fraction of each of the 19 Cityscapes classes.

    ``mask`` is an integer label map whose values are Cityscapes ``trainId``
    values 0..18; the total area is ``mask.size``. No mxnet dependency is
    involved.
    """
    mask = np.asarray(mask)
    total = mask.size
    if total == 0:
        raise ValueError("mask is empty")
    flat = mask.reshape(-1)
    if flat.min() < 0 or flat.max() >= len(CITYSCAPES_CLASSES):
        raise ValueError("mask contains label ids outside 0..18")
    counts = np.bincount(flat, minlength=len(CITYSCAPES_CLASSES))
    return {name: float(counts[i]) / total for i, name in enumerate(CITYSCAPES_CLASSES)}


def load_model(device: str = "auto"):
    """Load the pretrained DeepLabV3 (ResNet-101, Cityscapes) model.

    ``get_deeplab`` builds a DeepLabV3 network (not DeepLabV3+) and loads the
    ``deeplab_resnet101_citys`` weights from the gluoncv model store. Returns
    ``(model, ctx)``. ``device`` is one of ``auto``, ``cpu`` or ``gpu``;
    ``auto`` selects a GPU when one is visible to MXNet.
    """
    import gluoncv
    import mxnet as mx

    if device == "auto":
        ctx = mx.gpu() if mx.context.num_gpus() > 0 else mx.cpu()
    elif device == "gpu":
        ctx = mx.gpu()
    elif device == "cpu":
        ctx = mx.cpu()
    else:
        raise ValueError(f"unknown device: {device!r}")

    model = gluoncv.model_zoo.get_deeplab(
        dataset="citys", backbone="resnet101", pretrained=True, ctx=ctx
    )
    return model, ctx


def predict_mask(model, ctx, image_path: str) -> np.ndarray:
    """Run segmentation on one image and return an integer label map."""
    import mxnet as mx
    from gluoncv.data.transforms.presets.segmentation import test_transform
    from mxnet import image

    img = image.imread(image_path)
    img = test_transform(img, ctx)
    output = model.predict(img)
    predict = mx.nd.squeeze(mx.nd.argmax(output, 1)).asnumpy()
    return predict.astype(np.int32)


def _usable_path(value) -> bool:
    if pd.isna(value):
        return False
    path = str(value).strip()
    return bool(path) and os.path.isfile(path)


def _output_columns(id_column=None) -> list:
    columns = ["file"]
    if id_column is not None:
        columns.append(id_column)
    columns.extend(FRACTION_COLUMNS)
    return columns


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute 19-class Cityscapes pixel fractions for street-view images."
    )
    parser.add_argument("--input-csv", required=True, help="CSV with one image path per row")
    parser.add_argument("--path-column", default="path", help="column holding the image path")
    parser.add_argument("--output-csv", required=True, help="destination CSV")
    parser.add_argument(
        "--id-column",
        default=None,
        help="optional input column copied verbatim into the output (for example a "
        "row id), so shard outputs can be re-sorted after merging",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="inference device (default: auto)",
    )
    args = parser.parse_args(argv)

    data = pd.read_csv(args.input_csv)
    if args.path_column not in data.columns:
        parser.error(f"column {args.path_column!r} not found in {args.input_csv!r}")
    if args.id_column is not None and args.id_column not in data.columns:
        parser.error(f"column {args.id_column!r} not found in {args.input_csv!r}")

    model = ctx = None
    rows = []
    for i in range(len(data)):
        row = data.iloc[i]
        value = row[args.path_column]
        record = {"file": value}
        if args.id_column is not None:
            record[args.id_column] = row[args.id_column]
        if not _usable_path(value):
            if pd.isna(value) or not str(value).strip():
                print(f"warning: row {i} has no image path; writing NA", file=sys.stderr)
            else:
                print(
                    f"warning: row {i} path not found: {value}; writing NA",
                    file=sys.stderr,
                )
            record.update({column: pd.NA for column in FRACTION_COLUMNS})
        else:
            if model is None:
                model, ctx = load_model(args.device)
            mask = predict_mask(model, ctx, str(value))
            fractions = class_fractions(mask)
            record.update(zip(FRACTION_COLUMNS, fractions.values()))
        rows.append(record)

    frame = pd.DataFrame(rows, columns=_output_columns(args.id_column))
    out_dir = os.path.dirname(os.path.abspath(args.output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    frame.to_csv(args.output_csv, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Per-view indicators derived from Cityscapes-style label maps.

The vegetation share (Cityscapes class 8), also called the green view index,
is one indicator among the per-view class fractions. Requires the optional
segmentation extra when real images are scored.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from ..segmentation.seg_index import load_model, predict_mask

VEGETATION_CLASS = 8


def green_fraction(mask) -> float:
    """Vegetation area divided by total area of a label map."""
    mask = np.asarray(mask)
    total = mask.size
    if total == 0:
        raise ValueError("mask is empty")
    return float(np.count_nonzero(mask == VEGETATION_CLASS)) / total


def view_gvi(paths, predict_mask) -> list:
    """Score one GVI per path, with ``pd.NA`` for unusable paths.

    ``predict_mask`` is a callable ``path -> label map``; it is only invoked
    for existing files, which lets callers load a model lazily.
    """
    values = []
    for path in paths:
        if pd.isna(path):
            values.append(pd.NA)
            continue
        text = str(path).strip()
        if not text or not os.path.isfile(text):
            values.append(pd.NA)
            continue
        values.append(float(green_fraction(predict_mask(text))))
    return values


def _parse_columns(spec: str) -> list:
    columns = [part.strip() for part in spec.split(",")]
    return [column for column in columns if column]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-view class fractions and derived indicators "
            "(including the green view index) for street-view images."
        )
    )
    parser.add_argument("--input-csv", required=True, help="CSV with one image path per column")
    parser.add_argument(
        "--path-columns",
        default="fn0,fn90,fn180,fn270",
        help="comma-separated path columns (default: fn0,fn90,fn180,fn270)",
    )
    parser.add_argument("--output-csv", required=True, help="destination CSV")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="inference device (default: auto)",
    )
    args = parser.parse_args(argv)

    columns = _parse_columns(args.path_columns)
    if not columns:
        parser.error("--path-columns must name at least one column")

    data = pd.read_csv(args.input_csv)
    missing = [column for column in columns if column not in data.columns]
    if missing:
        parser.error(f"columns not found in {args.input_csv!r}: {', '.join(missing)}")

    state = {"model": None, "ctx": None}

    def _predict(path):
        if state["model"] is None:
            state["model"], state["ctx"] = load_model(args.device)
        return predict_mask(state["model"], state["ctx"], path)

    rows = []
    for i in range(len(data)):
        values = view_gvi([data.iloc[i][column] for column in columns], _predict)
        record = {"row": i}
        for column, value in zip(columns, values):
            record[f"veg_{column}"] = value
        rows.append(record)

    frame = pd.DataFrame(rows, columns=["row", *[f"veg_{c}" for c in columns]])
    out_dir = os.path.dirname(os.path.abspath(args.output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    frame.to_csv(args.output_csv, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())

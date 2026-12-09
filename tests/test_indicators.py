import numpy as np
import pandas as pd

from src.segmentation.seg_index import CITYSCAPES_CLASSES, FRACTION_COLUMNS, class_fractions
from src.segmentation.seg_index import main as seg_main
from src.streetview.indicators import green_fraction, view_gvi


def test_green_fraction_hand_built_mask():
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask.reshape(-1)[:6] = 8
    assert green_fraction(mask) == 0.3


def test_class_fractions_counts_and_keys():
    mask = np.array([[0, 1], [2, 8]], dtype=np.uint8)
    fractions = class_fractions(mask)
    assert set(fractions) == set(CITYSCAPES_CLASSES)
    assert len(fractions) == 19
    assert fractions["road"] == 0.25
    assert fractions["sidewalk"] == 0.25
    assert fractions["building"] == 0.25
    assert fractions["vegetation"] == 0.25
    assert fractions["sky"] == 0.0
    assert abs(sum(fractions.values()) - 1.0) < 1e-12


def test_view_gvi_with_injected_predict(tmp_path):
    image = tmp_path / "view.png"
    image.write_bytes(b"not really a png")

    def fake_predict_mask(path):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[:3] = 8
        return mask

    result = view_gvi(
        [str(image), None, np.nan, str(tmp_path / "missing.png")],
        fake_predict_mask,
    )
    assert result[0] == 0.3
    assert pd.isna(result[1])
    assert pd.isna(result[2])
    assert pd.isna(result[3])


def test_seg_main_writes_na_without_model(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("path\n" + str(tmp_path / "missing.png") + "\n")
    output = tmp_path / "out.csv"
    assert seg_main(["--input-csv", str(source), "--output-csv", str(output)]) == 0
    frame = pd.read_csv(output)
    assert list(frame.columns) == ["file", *FRACTION_COLUMNS]
    assert len(frame) == 1
    assert frame[list(FRACTION_COLUMNS)].isna().all().all()

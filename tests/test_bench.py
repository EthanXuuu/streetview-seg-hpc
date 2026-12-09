import pandas as pd

from bench_seg import main as bench_main


def test_stub_backend_writes_summary_and_per_image(tmp_path):
    summary = tmp_path / "bench.csv"
    per_image = tmp_path / "per_image.csv"

    code = bench_main(
        [
            "--backend",
            "stub",
            "--n",
            "3",
            "--size",
            "64",
            "--warmup",
            "1",
            "--output-csv",
            str(summary),
            "--per-image-csv",
            str(per_image),
        ]
    )

    assert code == 0
    frame = pd.read_csv(summary)
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["n"] == 3
    assert row["backend"] == "stub"
    assert row["images_per_s"] > 0
    assert list(frame.columns) == [
        "n",
        "backend",
        "device",
        "warmup",
        "mean_seconds",
        "median_seconds",
        "p95_seconds",
        "images_per_s",
    ]

    per = pd.read_csv(per_image)
    assert len(per) == 3
    assert list(per.columns) == ["image", "backend", "device", "seconds"]

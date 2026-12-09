"""Accumulated local effects (ALE) demo for a synthetic GVI model.

The data are entirely synthetic: ``gvi`` is drawn uniformly from [0, 1],
``distance_m`` uniformly from [0, 50], and the outcome is a nonlinear function
of ``gvi`` plus a linear distance term and noise. A gradient boosting model is
fit and a first-order ALE curve for ``gvi`` is computed from scratch using
quantile bins, local effects, a cumulative sum and centring.

First-order ALE follows Apley, D. W. and Zhu, J. (2020), "Visualizing the
effects of predictor variables in black box supervised learning models",
Journal of the Royal Statistical Society: Series B, 82(4), 1059-1086.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "generated"
N_ROWS = 2000
N_BINS = 20
SEED = 0


def first_order_ale(predict, frame: pd.DataFrame, feature: str, n_bins: int = N_BINS):
    """Return a first-order ALE table of bin edges and effect values."""
    values = frame[feature].to_numpy()
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
    n_intervals = len(edges) - 1
    in_bin = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, n_intervals - 1)

    local = np.zeros(n_intervals)
    for k in range(n_intervals):
        members = in_bin == k
        if not members.any():
            continue
        upper = frame.loc[members].copy()
        lower = frame.loc[members].copy()
        upper[feature] = edges[k + 1]
        lower[feature] = edges[k]
        local[k] = np.mean(predict(upper) - predict(lower))

    cumulative = np.concatenate(([0.0], np.cumsum(local)))
    weights = np.bincount(in_bin, minlength=n_intervals).astype(float)
    weights /= weights.sum()
    midpoint = 0.5 * (cumulative[:-1] + cumulative[1:])
    centred = cumulative - float(np.sum(weights * midpoint))

    return pd.DataFrame({feature: edges, "ale": centred})


def make_data():
    rng = np.random.default_rng(SEED)
    gvi = rng.uniform(0.0, 1.0, N_ROWS)
    distance_m = rng.uniform(0.0, 50.0, N_ROWS)
    outcome = 5.0 + 3.0 * np.sin(3.0 * gvi) + 0.08 * distance_m + rng.normal(0.0, 0.5, N_ROWS)
    frame = pd.DataFrame({"gvi": gvi, "distance_m": distance_m})
    return frame, outcome


def main() -> None:
    frame, outcome = make_data()
    model = GradientBoostingRegressor(random_state=0)
    model.fit(frame, outcome)

    table = first_order_ale(model.predict, frame, "gvi")
    print("First-order ALE for gvi (synthetic data)")
    print(table.round(4).to_string(index=False))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipped the ALE plot")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.step(table["gvi"], table["ale"], where="post", color="#2f6f4e")
    ax.axhline(0.0, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_xlabel("gvi")
    ax.set_ylabel("ALE (outcome units)")
    ax.set_title("First-order ALE of gvi (synthetic)")
    fig.tight_layout()
    target = OUT_DIR / "ale_gvi.png"
    fig.savefig(target, dpi=150)
    plt.close(fig)
    print(f"wrote {target.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()

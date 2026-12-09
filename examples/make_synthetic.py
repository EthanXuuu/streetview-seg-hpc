"""Generate deterministic synthetic street-view images and label masks.

Every pixel is drawn with numpy and Pillow; no real imagery, coordinates or
downloads are involved. Masks use a Cityscapes-like subset of ids:
0 road, 1 sidewalk, 2 building, 8 vegetation, 10 sky.
"""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "generated"

WIDTH, HEIGHT = 320, 240
ROAD, SIDEWALK, BUILDING, VEGETATION, SKY = 0, 1, 2, 8, 10
N_VIEWS = 4
BASE_SEED = 2026


def make_scene(seed: int):
    """Return one synthetic ``(image, mask)`` pair as uint8 arrays."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]

    mask = np.full((HEIGHT, WIDTH), SKY, dtype=np.uint8)
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)

    horizon = int(rng.integers(140, 160))
    t = np.clip(yy / horizon, 0.0, 1.0)[..., None]
    top = np.array([110, 170, 225], dtype=float)
    low = np.array([215, 230, 240], dtype=float)
    image[:] = (top * (1.0 - t) + low * t).astype(np.uint8)

    ground = yy >= horizon
    mask[ground] = SIDEWALK
    image[ground] = (150, 150, 145)

    half_top = 0.12 * WIDTH
    half_bottom = 0.46 * WIDTH
    depth = np.clip((yy - horizon) / max(HEIGHT - 1 - horizon, 1), 0.0, 1.0)
    half = half_top + (half_bottom - half_top) * depth
    road = ground & (np.abs(xx - WIDTH / 2) <= half)
    mask[road] = ROAD
    image[road] = (70, 70, 72)

    dashed = road & (np.abs(xx - WIDTH / 2) < 2) & ((yy - horizon) // 16 % 2 == 0)
    image[dashed] = (230, 230, 210)

    bx = int(rng.integers(10, 90))
    bw = int(rng.integers(70, 120))
    by = int(rng.integers(45, 80))
    building = (yy >= by) & (yy < horizon) & (xx >= bx) & (xx < bx + bw)
    mask[building] = BUILDING
    shade = int(rng.integers(120, 160))
    image[building] = (shade, int(shade * 0.72), int(shade * 0.55))

    cx = int(rng.integers(195, 300))
    cy = int(rng.integers(80, 140))
    radius = int(rng.integers(30, 45))
    crown = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
    mask[crown] = VEGETATION
    image[crown] = (40, 110 + int(rng.integers(0, 30)), 50)

    return image, mask


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for index in range(N_VIEWS):
        image, mask = make_scene(BASE_SEED + index)
        Image.fromarray(image, mode="RGB").save(OUT_DIR / f"view{index}.png")
        Image.fromarray(mask, mode="L").save(OUT_DIR / f"mask{index}.png")
        shares = {label: float(np.mean(mask == label)) for label in (ROAD, SIDEWALK, BUILDING, VEGETATION, SKY)}
        summary = ", ".join(f"{label}={share:.2f}" for label, share in shares.items())
        print(f"view{index}.png + mask{index}.png  {WIDTH}x{HEIGHT}  shares: {summary}")

    print(f"wrote {2 * N_VIEWS} synthetic files to {OUT_DIR.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()

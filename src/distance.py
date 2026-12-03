from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "frames" / "manifest.csv"
LABELS_CLEAN_DIR = PROJECT_ROOT / "data" / "labels_clean"

DEFAULT_FOV_DEG = 78.0
DEFAULT_CAR_LENGTH_M = 4.5

BAND_NEAR = "0-200m"
BAND_FAR = "200-400m"
BAND_BEYOND = ">400m"


def focal_length_px(img_w: int, img_h: int, fov_deg: float = DEFAULT_FOV_DEG) -> float:
    """Compute focal length in pixels using the long edge (handles landscape and rotated portrait)."""
    long_edge = max(img_w, img_h)
    return long_edge / (2.0 * math.tan(math.radians(fov_deg / 2.0)))


def estimate_distance_m(
    w_px: float,
    h_px: float,
    img_w: int,
    img_h: int,
    fov_deg: float = DEFAULT_FOV_DEG,
    car_length_m: float = DEFAULT_CAR_LENGTH_M,
) -> float:
    """Estimate slant distance in meters via pinhole model using max(w_px, h_px) as car length."""
    box_len_px = max(w_px, h_px, 1e-6)
    f_px = focal_length_px(img_w, img_h, fov_deg=fov_deg)
    return (car_length_m * f_px) / box_len_px


def assign_band(distance_m: float) -> str:
    if distance_m < 200.0:
        return BAND_NEAR
    if distance_m <= 400.0:
        return BAND_FAR
    return BAND_BEYOND


def summarize_dataset_bands(fov_deg: float, car_length_m: float) -> None:
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_split: dict[str, Counter] = {"train": Counter(), "val": Counter(), "eval": Counter()}
    distances_by_split: dict[str, list[float]] = {"train": [], "val": [], "eval": []}

    for row in rows:
        split = row["split"]
        img_w = int(row["width"])
        img_h = int(row["height"])
        stem = Path(row["frame_path"]).stem
        txt_path = LABELS_CLEAN_DIR / split / f"{stem}.txt"
        if not txt_path.exists():
            continue

        for line in txt_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            bw_norm = float(parts[3])
            bh_norm = float(parts[4])
            d_m = estimate_distance_m(
                w_px=bw_norm * img_w,
                h_px=bh_norm * img_h,
                img_w=img_w,
                img_h=img_h,
                fov_deg=fov_deg,
                car_length_m=car_length_m,
            )
            by_split[split][assign_band(d_m)] += 1
            distances_by_split[split].append(d_m)

    print(f"Distance distribution (Option A: max(w, h), FOV={fov_deg} deg, L_ref={car_length_m} m):")
    print(f"{'Split':<8} {'0-200m':>10} {'200-400m':>10} {'>400m':>10} {'Min(m)':>10} {'Median(m)':>10} {'Max(m)':>10}")
    for split in ("train", "val", "eval"):
        c = by_split[split]
        ds = sorted(distances_by_split[split])
        d_min = ds[0] if ds else 0.0
        d_med = ds[len(ds) // 2] if ds else 0.0
        d_max = ds[-1] if ds else 0.0
        print(
            f"{split:<8} {c[BAND_NEAR]:>10} {c[BAND_FAR]:>10} {c[BAND_BEYOND]:>10} "
            f"{d_min:>10.1f} {d_med:>10.1f} {d_max:>10.1f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pinhole distance estimation and dataset band audit.")
    parser.add_argument("--fov", type=float, default=DEFAULT_FOV_DEG)
    parser.add_argument("--car-length", type=float, default=DEFAULT_CAR_LENGTH_M)
    args = parser.parse_args()
    summarize_dataset_bands(args.fov, args.car_length)

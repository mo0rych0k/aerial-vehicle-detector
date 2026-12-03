from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS_RAW_DIR = PROJECT_ROOT / "data" / "labels_raw"
LABELS_CLEAN_DIR = PROJECT_ROOT / "data" / "labels_clean"


def extract_image_stem(image_ref: str) -> str:
    """Extract frame filename stem from Label Studio /data/local-files/?d=... or file path."""
    parsed = urlparse(image_ref)
    qs = parse_qs(parsed.query)
    if "d" in qs and qs["d"]:
        return Path(qs["d"][0]).stem
    return Path(parsed.path).stem


def ls_result_to_yolo_boxes(task: dict) -> list[tuple[float, float, float, float]]:
    """Convert latest non-cancelled Label Studio annotation into normalized (cx, cy, w, h) boxes."""
    annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled", False)]
    if not annotations:
        raise ValueError(f"Task {task.get('id')} has no submitted annotation.")

    # Use the latest annotation if multiple exist
    latest = max(annotations, key=lambda a: a.get("updated_at", ""))
    boxes: list[tuple[float, float, float, float]] = []
    for item in latest.get("result", []):
        if item.get("type") != "rectanglelabels":
            continue
        val = item["value"]
        x_pct = float(val["x"])
        y_pct = float(val["y"])
        w_pct = float(val["width"])
        h_pct = float(val["height"])

        x1 = max(0.0, min(1.0, x_pct / 100.0))
        y1 = max(0.0, min(1.0, y_pct / 100.0))
        w = max(0.0, min(1.0 - x1, w_pct / 100.0))
        h = max(0.0, min(1.0 - y1, h_pct / 100.0))
        if w <= 0.0 or h <= 0.0:
            continue
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        boxes.append((cx, cy, w, h))
    return boxes


def load_yolo_boxes(txt_path: Path) -> list[tuple[float, float, float, float]]:
    if not txt_path.exists():
        return []
    boxes = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            boxes.append((float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return boxes


def compute_iou_matrix(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> np.ndarray:
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    ax1, ay1 = a[:, 0:1] - a[:, 2:3] / 2.0, a[:, 1:2] - a[:, 3:4] / 2.0
    ax2, ay2 = a[:, 0:1] + a[:, 2:3] / 2.0, a[:, 1:2] + a[:, 3:4] / 2.0
    bx1, by1 = b[:, 0:1].T - b[:, 2:3].T / 2.0, b[:, 1:2].T - b[:, 3:4].T / 2.0
    bx2, by2 = b[:, 0:1].T + b[:, 2:3].T / 2.0, b[:, 1:2].T + b[:, 3:4].T / 2.0

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def diff_frame_boxes(
    raw_boxes: list[tuple[float, float, float, float]],
    clean_boxes: list[tuple[float, float, float, float]],
    match_iou: float = 0.30,
    unchanged_iou: float = 0.995,
) -> dict[str, int]:
    """Compare raw pseudo-labels vs human-corrected boxes via optimal Hungarian IoU matching."""
    if not raw_boxes and not clean_boxes:
        return {"unchanged": 0, "fixed": 0, "added": 0, "removed": 0}
    if not raw_boxes:
        return {"unchanged": 0, "fixed": 0, "added": len(clean_boxes), "removed": 0}
    if not clean_boxes:
        return {"unchanged": 0, "fixed": 0, "added": 0, "removed": len(raw_boxes)}

    iou = compute_iou_matrix(raw_boxes, clean_boxes)
    row_ind, col_ind = linear_sum_assignment(-iou)

    unchanged = 0
    fixed = 0
    matched_raw = 0
    for r, c in zip(row_ind, col_ind):
        val = iou[r, c]
        if val >= match_iou:
            matched_raw += 1
            if val >= unchanged_iou:
                unchanged += 1
            else:
                fixed += 1

    removed = len(raw_boxes) - matched_raw
    added = len(clean_boxes) - matched_raw
    return {"unchanged": unchanged, "fixed": fixed, "added": added, "removed": removed}


def export_split(split: str, export_json_path: Path) -> dict[str, int]:
    tasks = json.loads(export_json_path.read_text(encoding="utf-8"))
    out_dir = LABELS_CLEAN_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_txt in out_dir.glob("*.txt"):
        old_txt.unlink()

    LABELS_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    (LABELS_CLEAN_DIR / "classes.txt").write_text("vehicle\n", encoding="utf-8")

    totals = {"frames": 0, "raw_boxes": 0, "clean_boxes": 0, "unchanged": 0, "fixed": 0, "added": 0, "removed": 0}
    for task in tasks:
        stem = extract_image_stem(task["data"]["image"])
        clean_boxes = ls_result_to_yolo_boxes(task)
        raw_boxes = load_yolo_boxes(LABELS_RAW_DIR / split / f"{stem}.txt")

        lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in clean_boxes]
        (out_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        d = diff_frame_boxes(raw_boxes, clean_boxes)
        totals["frames"] += 1
        totals["raw_boxes"] += len(raw_boxes)
        totals["clean_boxes"] += len(clean_boxes)
        for k in ("unchanged", "fixed", "added", "removed"):
            totals[k] += d[k]

    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Label Studio JSON export to clean YOLO labels & diff stats.")
    parser.add_argument("--split", required=True, choices=["train", "val", "eval"])
    parser.add_argument("--json", required=True, type=Path, help="Path to Label Studio exported JSON file")
    args = parser.parse_args()

    stats = export_split(args.split, args.json.resolve())
    print(f"[{args.split}] frames={stats['frames']}")
    print(f"  raw_boxes  : {stats['raw_boxes']}")
    print(f"  clean_boxes: {stats['clean_boxes']}")
    print(f"  unchanged  : {stats['unchanged']}")
    print(f"  fixed      : {stats['fixed']}")
    print(f"  added      : {stats['added']}")
    print(f"  removed    : {stats['removed']}")


if __name__ == "__main__":
    main()

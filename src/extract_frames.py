from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "data.yaml"
MANIFEST_FIELDS = [
    "frame_path",
    "split",
    "video_id",
    "frame_idx",
    "timestamp_sec",
    "src_fps",
    "target_fps",
    "width",
    "height",
]


def resolve_from_config(config_dir: Path, raw_path: str) -> Path:
    """Resolve a path relative to the YAML config directory (or absolute if given)."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (config_dir / candidate).resolve()


def clear_split_dirs(output_dir: Path, splits: set[str]) -> None:
    """Remove previously extracted .jpg frames in target split dirs for idempotent reruns."""
    for split in splits:
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for old_img in split_dir.glob("*.jpg"):
            old_img.unlink()


def extract_video_frames(
    video_cfg: dict,
    config_dir: Path,
    output_dir: Path,
    jpeg_quality: int,
) -> list[dict]:
    """Sample frames from one video on a uniform time grid and save them to disk."""
    video_id = str(video_cfg["video_id"])
    split = str(video_cfg["split"])
    target_fps = float(video_cfg["target_fps"])
    video_path = resolve_from_config(config_dir, str(video_cfg["path"]))

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if target_fps <= 0:
        raise ValueError(f"target_fps must be positive for {video_id}, got {target_fps}")

    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    rows: list[dict] = []
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if src_fps <= 0:
            raise RuntimeError(f"Invalid source FPS ({src_fps}) for {video_path}")

        step_sec = 1.0 / target_fps
        next_sample_t = 0.0
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_sec = frame_idx / src_fps
            if timestamp_sec + 1e-9 >= next_sample_t:
                height, width = frame.shape[:2]
                out_path = split_dir / f"{video_id}_f{frame_idx:06d}.jpg"
                ok = cv2.imwrite(
                    str(out_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                )
                if not ok:
                    raise RuntimeError(f"Failed to write frame: {out_path}")

                rel_frame_path = out_path.relative_to(PROJECT_ROOT).as_posix()
                rows.append(
                    {
                        "frame_path": rel_frame_path,
                        "split": split,
                        "video_id": video_id,
                        "frame_idx": frame_idx,
                        "timestamp_sec": round(timestamp_sec, 4),
                        "src_fps": round(src_fps, 4),
                        "target_fps": target_fps,
                        "width": width,
                        "height": height,
                    }
                )
                while next_sample_t <= timestamp_sec + 1e-9:
                    next_sample_t += step_sec

            frame_idx += 1
    finally:
        cap.release()

    return rows


def main(config_path: Path) -> None:
    config_path = config_path.resolve()
    config_dir = config_path.parent

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = resolve_from_config(config_dir, str(config["output_dir"]))
    manifest_path = resolve_from_config(config_dir, str(config["manifest_path"]))
    jpeg_quality = int(config.get("jpeg_quality", 95))
    videos = config["videos"]

    splits = {str(v["split"]) for v in videos}
    clear_split_dirs(output_dir, splits)

    all_rows: list[dict] = []
    split_counts: dict[str, int] = defaultdict(int)

    for video_cfg in videos:
        rows = extract_video_frames(
            video_cfg=video_cfg,
            config_dir=config_dir,
            output_dir=output_dir,
            jpeg_quality=jpeg_quality,
        )
        all_rows.extend(rows)
        split_counts[str(video_cfg["split"])] += len(rows)
        print(
            f"[{video_cfg['split']:<5}] video={video_cfg['video_id']} "
            f"target_fps={video_cfg['target_fps']} -> {len(rows)} frames"
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nSummary by split:")
    for split_name in ("train", "val", "eval"):
        print(f"  {split_name:<5}: {split_counts[split_name]} frames")
    print(f"  total: {len(all_rows)} frames -> {manifest_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract video frames on a uniform time grid.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    main(args.config)

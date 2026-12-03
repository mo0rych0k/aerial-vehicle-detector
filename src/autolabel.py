from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
from sahi import AutoDetectionModel
from sahi.models.ultralytics import UltralyticsDetectionModel
from sahi.predict import get_sliced_prediction
from tqdm import tqdm
from ultralytics import YOLOWorld
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "autolabel.yaml"


def resolve_from_config(config_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (config_dir / candidate).resolve()


def build_detection_model(
    model_cfg: dict,
    weights_dir: Path,
    device: str,
    conf_threshold: float,
    image_size: int,
):
    """Load either a COCO YOLO model or a YOLO-World open-vocab model wrapped for SAHI."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = str(weights_dir / model_cfg["weights"])
    kind = model_cfg["kind"]

    if kind == "coco":
        det_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=weights_path,
            confidence_threshold=conf_threshold,
            device=device,
            image_size=image_size,
        )
        keep_classes = set(model_cfg["keep_class_names"])
        return det_model, keep_classes

    if kind == "world":
        prompts = list(model_cfg["prompts"])
        world = YOLOWorld(weights_path)
        world.to(device)
        world.set_classes(prompts)
        det_model = UltralyticsDetectionModel(
            model_path=weights_path,
            confidence_threshold=conf_threshold,
            device=device,
            image_size=image_size,
            load_at_init=False,
        )
        det_model.category_mapping = {str(i): name for i, name in enumerate(prompts)}
        det_model.set_model(world)
        return det_model, set(prompts)

    raise ValueError(f"Unknown model kind: {kind}")


def predict_boxes_xyxy(
    image_path: Path,
    det_model,
    keep_classes: set[str],
    sahi_cfg: dict,
) -> list[tuple[float, float, float, float, float, str]]:
    """Run SAHI sliced prediction and filter boxes to vehicle categories."""
    result = get_sliced_prediction(
        str(image_path),
        det_model,
        slice_height=int(sahi_cfg["slice_height"]),
        slice_width=int(sahi_cfg["slice_width"]),
        overlap_height_ratio=float(sahi_cfg["overlap_height_ratio"]),
        overlap_width_ratio=float(sahi_cfg["overlap_width_ratio"]),
        perform_standard_pred=bool(sahi_cfg["perform_standard_pred"]),
        postprocess_type=str(sahi_cfg["postprocess_type"]),
        postprocess_match_metric=str(sahi_cfg["postprocess_match_metric"]),
        postprocess_match_threshold=float(sahi_cfg["postprocess_match_threshold"]),
        postprocess_class_agnostic=bool(sahi_cfg["postprocess_class_agnostic"]),
        verbose=0,
    )

    boxes = []
    for pred in result.object_prediction_list:
        if pred.category.name not in keep_classes:
            continue
        x1, y1, x2, y2 = pred.bbox.to_xyxy()
        boxes.append((float(x1), float(y1), float(x2), float(y2), float(pred.score.value), pred.category.name))
    return boxes


def save_yolo_labels(
    boxes: list[tuple[float, float, float, float, float, str]],
    width: int,
    height: int,
    out_txt_path: Path,
) -> int:
    """Write boxes in single-class YOLO format (0 cx cy w h)."""
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for x1, y1, x2, y2, _, _ in boxes:
        cx1 = max(0.0, min(float(width), x1))
        cy1 = max(0.0, min(float(height), y1))
        cx2 = max(0.0, min(float(width), x2))
        cy2 = max(0.0, min(float(height), y2))
        bw = (cx2 - cx1) / width
        bh = (cy2 - cy1) / height
        if bw <= 0.0 or bh <= 0.0:
            continue
        cx = ((cx1 + cx2) / 2.0) / width
        cy = ((cy1 + cy2) / 2.0) / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    out_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def draw_preview(
    image_path: Path,
    boxes: list[tuple[float, float, float, float, float, str]],
    title: str,
    out_img_path: Path,
) -> None:
    img = cv2.imread(str(image_path))
    for x1, y1, x2, y2, score, label in boxes:
        p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
        cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{label}:{score:.2f}",
            (p1[0], max(14, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(img, title, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 3, cv2.LINE_AA)
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def load_manifest(manifest_path: Path) -> list[dict]:
    with manifest_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_train_preview_rows(rows: list[dict]) -> list[dict]:
    """Pick 1 representative frame (middle frame) per unique train video (never eval)."""
    by_video: dict[str, list[dict]] = {}
    for row in rows:
        if row["split"] == "train":
            by_video.setdefault(row["video_id"], []).append(row)
    return [v_rows[len(v_rows) // 2] for v_rows in by_video.values()]


def run_preview(config: dict, config_dir: Path, only_model: str | None = None) -> None:
    manifest_path = resolve_from_config(config_dir, config["manifest_path"])
    preview_dir = resolve_from_config(config_dir, config["preview_dir"])
    weights_dir = resolve_from_config(config_dir, config["weights_dir"])
    rows = select_train_preview_rows(load_manifest(manifest_path))

    models_to_run = (
        {only_model: config["models"][only_model]} if only_model else config["models"]
    )
    conf_tag = str(config["conf_threshold"]).replace(".", "")

    for model_name, model_cfg in models_to_run.items():
        print(f"\n=== Previewing model '{model_name}' ({model_cfg['weights']}, conf={config['conf_threshold']}) ===")
        det_model, keep_classes = build_detection_model(
            model_cfg=model_cfg,
            weights_dir=weights_dir,
            device=config["device"],
            conf_threshold=float(config["conf_threshold"]),
            image_size=int(config["image_size"]),
        )
        for row in rows:
            img_path = PROJECT_ROOT / row["frame_path"]
            t0 = time.perf_counter()
            boxes = predict_boxes_xyxy(img_path, det_model, keep_classes, config["sahi"])
            dt = time.perf_counter() - t0
            out_img = preview_dir / f"{img_path.stem}_{model_name}_c{conf_tag}.jpg"
            draw_preview(img_path, boxes, f"{model_name} c={config['conf_threshold']} | n={len(boxes)} | {dt:.2f}s", out_img)
            print(
                f"  {img_path.name} ({row['width']}x{row['height']}): "
                f"{len(boxes)} boxes in {dt:.2f}s -> {out_img.relative_to(PROJECT_ROOT)}"
            )


def run_full(config: dict, config_dir: Path, target_splits: set[str] | None = None) -> None:
    manifest_path = resolve_from_config(config_dir, config["manifest_path"])
    labels_raw_dir = resolve_from_config(config_dir, config["labels_raw_dir"])
    weights_dir = resolve_from_config(config_dir, config["weights_dir"])
    rows = load_manifest(manifest_path)
    if target_splits:
        rows = [r for r in rows if r["split"] in target_splits]

    model_name = config["active_model"]
    model_cfg = config["models"][model_name]
    print(f"Running full autolabel with '{model_name}' ({model_cfg['weights']}) on splits={sorted(target_splits) if target_splits else 'all'}...")
    det_model, keep_classes = build_detection_model(
        model_cfg=model_cfg,
        weights_dir=weights_dir,
        device=config["device"],
        conf_threshold=float(config["conf_threshold"]),
        image_size=int(config["image_size"]),
    )

    labels_raw_dir.mkdir(parents=True, exist_ok=True)
    (labels_raw_dir / "classes.txt").write_text("vehicle\n", encoding="utf-8")

    split_boxes: dict[str, int] = {}
    for row in tqdm(rows, desc=f"Autolabel ({model_name})"):
        img_path = PROJECT_ROOT / row["frame_path"]
        out_txt = labels_raw_dir / row["split"] / f"{img_path.stem}.txt"
        boxes = predict_boxes_xyxy(img_path, det_model, keep_classes, config["sahi"])
        count = save_yolo_labels(boxes, int(row["width"]), int(row["height"]), out_txt)
        split_boxes[row["split"]] = split_boxes.get(row["split"], 0) + count

    print("\nRaw boxes generated:")
    for split_name, total in split_boxes.items():
        print(f"  {split_name:<5}: {total} boxes")
    print(f"Total: {sum(split_boxes.values())} boxes -> {labels_raw_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model-assisted pseudo-labeling with SAHI.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--mode", choices=["preview", "run"], default="preview")
    parser.add_argument("--model", type=str, default=None, help="Preview only one model key (coco or world)")
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "eval"], default=None, help="Splits to process in --mode run")
    args = parser.parse_args()

    cfg_path = args.config.resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.mode == "preview":
        run_preview(cfg, cfg_path.parent, only_model=args.model)
    else:
        run_full(cfg, cfg_path.parent, target_splits=set(args.splits) if args.splits else None)

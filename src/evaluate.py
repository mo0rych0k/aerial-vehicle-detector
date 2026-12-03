from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from distance import BAND_BEYOND, BAND_FAR, BAND_NEAR, assign_band, estimate_distance_m

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "frames" / "manifest.csv"
LABELS_CLEAN_DIR = PROJECT_ROOT / "data" / "labels_clean"
RAW_VIDEOS_DIR = PROJECT_ROOT / "data" / "raw_videos"

TARGET_BANDS = (BAND_NEAR, BAND_FAR)


def load_manifest_split(split: str) -> list[dict]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: (r["video_id"], int(r["frame_idx"])))
    return rows


def load_gt_boxes_xyxy(txt_path: Path, img_w: int, img_h: int) -> list[tuple[float, float, float, float]]:
    if not txt_path.exists():
        return []
    boxes = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = float(parts[1]) * img_w, float(parts[2]) * img_h, float(parts[3]) * img_w, float(parts[4]) * img_h
        boxes.append((cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0))
    return boxes


def box_iou_matrix(preds: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """Compute (N_pred, N_gt) IoU matrix for xyxy boxes."""
    px1, py1, px2, py2 = preds[:, 0:1], preds[:, 1:2], preds[:, 2:3], preds[:, 3:4]
    gx1, gy1, gx2, gy2 = gts[:, 0:1].T, gts[:, 1:2].T, gts[:, 2:3].T, gts[:, 3:4].T

    ix1 = np.maximum(px1, gx1)
    iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2)
    iy2 = np.minimum(py2, gy2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    area_g = np.maximum(0.0, gx2 - gx1) * np.maximum(0.0, gy2 - gy1)
    union = area_p + area_g - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_ap(tp_flags: list[int], scores: list[float], total_gt: int) -> float:
    """Compute standard all-point interpolated Average Precision (AP@0.5)."""
    if total_gt == 0 or not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    tp = np.asarray(tp_flags, dtype=np.float64)[order]
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / float(total_gt)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def predict_split(
    model: YOLO,
    rows: list[dict],
    imgsz: int,
    device: str,
    min_conf: float = 0.001,
) -> list[dict]:
    """Run single-pass inference on all frames in a split and cache raw predictions."""
    frame_records = []
    for row in rows:
        img_path = PROJECT_ROOT / row["frame_path"]
        img_w, img_h = int(row["width"]), int(row["height"])
        stem = img_path.stem
        gt_boxes = load_gt_boxes_xyxy(LABELS_CLEAN_DIR / row["split"] / f"{stem}.txt", img_w, img_h)

        res = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=min_conf,
            iou=0.5,
            device=device,
            max_det=300,
            verbose=False,
        )[0]

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, conf in zip(xyxy, confs):
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                d_m = estimate_distance_m(x2 - x1, y2 - y1, img_w, img_h)
                preds.append((x1, y1, x2, y2, float(conf), assign_band(d_m), d_m))

        gt_with_bands = []
        for x1, y1, x2, y2 in gt_boxes:
            d_m = estimate_distance_m(x2 - x1, y2 - y1, img_w, img_h)
            gt_with_bands.append((x1, y1, x2, y2, assign_band(d_m), d_m))

        frame_records.append(
            {
                "frame_path": row["frame_path"],
                "video_id": row["video_id"],
                "timestamp_sec": float(row["timestamp_sec"]),
                "target_fps": float(row["target_fps"]),
                "width": img_w,
                "height": img_h,
                "gt": gt_with_bands,
                "preds": preds,
            }
        )
    return frame_records


def score_records(frame_records: list[dict], conf_threshold: float, iou_threshold: float = 0.5) -> dict:
    """Evaluate range-stratified metrics using global frame IoU matching to avoid boundary double-penalties."""
    stats = {
        band: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "gt_total": 0,
            "first_gt_t": None,
            "first_tp_t": None,
            "ap_tp": [],
            "ap_scores": [],
        }
        for band in (BAND_NEAR, BAND_FAR, BAND_BEYOND)
    }

    n_frames = len(frame_records)
    duration_sec = 0.0
    if frame_records:
        # Sum per-video sampled span (or N_frames / fps)
        by_vid: dict[str, list[dict]] = {}
        for rec in frame_records:
            by_vid.setdefault(rec["video_id"], []).append(rec)
        for recs in by_vid.values():
            fps = recs[0]["target_fps"]
            duration_sec += len(recs) / fps

    for rec in frame_records:
        t_sec = rec["timestamp_sec"]
        gt_list = rec["gt"]
        for _, _, _, _, band, _ in gt_list:
            stats[band]["gt_total"] += 1
            if stats[band]["first_gt_t"] is None:
                stats[band]["first_gt_t"] = t_sec

        # All predictions sorted descending for AP and thresholded for point metrics
        all_preds = sorted(rec["preds"], key=lambda p: -p[4])
        if all_preds and gt_list:
            pred_arr = np.asarray([p[:4] for p in all_preds], dtype=np.float64)
            gt_arr = np.asarray([g[:4] for g in gt_list], dtype=np.float64)
            iou_mat = box_iou_matrix(pred_arr, gt_arr)
        else:
            iou_mat = np.zeros((len(all_preds), len(gt_list)), dtype=np.float64)

        # Match predictions (first at thresholded conf for TP/FP/FN, and across all confs for AP@0.5)
        matched_gt_thresh = set()
        matched_gt_ap = set()

        for p_idx, (_, _, _, _, score, pred_band, _) in enumerate(all_preds):
            # AP matching across all predictions
            best_gt_ap = -1
            best_iou_ap = iou_threshold
            for g_idx in range(len(gt_list)):
                if g_idx in matched_gt_ap:
                    continue
                if iou_mat[p_idx, g_idx] >= best_iou_ap:
                    best_iou_ap = float(iou_mat[p_idx, g_idx])
                    best_gt_ap = g_idx
            if best_gt_ap >= 0:
                matched_gt_ap.add(best_gt_ap)
                gt_band = gt_list[best_gt_ap][4]
                stats[gt_band]["ap_tp"].append(1)
                stats[gt_band]["ap_scores"].append(score)
            else:
                stats[pred_band]["ap_tp"].append(0)
                stats[pred_band]["ap_scores"].append(score)

            # Thresholded point metrics
            if score < conf_threshold:
                continue
            best_gt = -1
            best_iou = iou_threshold
            for g_idx in range(len(gt_list)):
                if g_idx in matched_gt_thresh:
                    continue
                if iou_mat[p_idx, g_idx] >= best_iou:
                    best_iou = float(iou_mat[p_idx, g_idx])
                    best_gt = g_idx
            if best_gt >= 0:
                matched_gt_thresh.add(best_gt)
                gt_band = gt_list[best_gt][4]
                stats[gt_band]["tp"] += 1
                if stats[gt_band]["first_tp_t"] is None:
                    stats[gt_band]["first_tp_t"] = t_sec
            else:
                stats[pred_band]["fp"] += 1

        for g_idx, (_, _, _, _, gt_band, _) in enumerate(gt_list):
            if g_idx not in matched_gt_thresh:
                stats[gt_band]["fn"] += 1

    results = {"n_frames": n_frames, "duration_sec": duration_sec, "conf": conf_threshold, "bands": {}}
    for band in TARGET_BANDS:
        s = stats[band]
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        det_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        fp_per_min_real = (fp * 60.0 / duration_sec) if duration_sec > 0 else 0.0
        fp_per_min_pdf = (fp * 60.0 / n_frames) if n_frames > 0 else 0.0
        ttff = (
            max(0.0, s["first_tp_t"] - s["first_gt_t"])
            if (s["first_tp_t"] is not None and s["first_gt_t"] is not None)
            else None
        )
        ap50 = compute_ap(s["ap_tp"], s["ap_scores"], s["gt_total"])
        results["bands"][band] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gt_total": s["gt_total"],
            "detection_rate": det_rate,
            "precision": precision,
            "false_alarms_per_min": fp_per_min_real,
            "false_alarms_per_min_pdf_formula": fp_per_min_pdf,
            "ttff_sec": ttff,
            "map50": ap50,
        }
    return results


def save_eval_visuals(
    model: YOLO,
    frame_records: list[dict],
    conf_threshold: float,
    imgsz: int,
    device: str,
    out_dir: Path,
) -> None:
    """Save comparison frames (GT green vs Pred cyan) and a short annotated eval demo video."""
    frames_out = out_dir / "eval_frames"
    frames_out.mkdir(parents=True, exist_ok=True)
    for old in frames_out.glob("*.jpg"):
        old.unlink()

    # Pick 4 evenly spaced eval frames across the clip
    indices = [0, len(frame_records) // 3, (2 * len(frame_records)) // 3, len(frame_records) - 1]
    for idx in indices:
        rec = frame_records[idx]
        img = cv2.imread(str(PROJECT_ROOT / rec["frame_path"]))
        for x1, y1, x2, y2, band, _ in rec["gt"]:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
        for x1, y1, x2, y2, score, band, d_m in rec["preds"]:
            if score < conf_threshold:
                continue
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 200, 0), 2)
            cv2.putText(
                img,
                f"{score:.2f} {int(round(d_m))}m",
                (int(x1), max(14, int(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 200, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            img,
            f"GT=green | Pred=cyan (conf>={conf_threshold:.2f}) | t={rec['timestamp_sec']:.1f}s",
            (24, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out_jpg = frames_out / f"{Path(rec['frame_path']).stem}_compare.jpg"
        cv2.imwrite(str(out_jpg), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Render short annotated eval video (downsample to 1080p-width / 30fps so it fits nicely in GitHub)
    eval_videos = sorted((RAW_VIDEOS_DIR / "eval").glob("*.mp4"))
    if not eval_videos:
        return
    video_path = eval_videos[0]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return

    out_video = out_dir / "eval_demo.mp4"
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    stride = max(1, int(round(src_fps / 30.0)))
    out_fps = src_fps / stride
    scale = 1080.0 / max(src_w, src_h)
    out_w = int(round(src_w * scale)) // 2 * 2
    out_h = int(round(src_h * scale)) // 2 * 2

    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
    try:
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % stride == 0:
                res = model.predict(source=frame, imgsz=imgsz, conf=conf_threshold, iou=0.5, device=device, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    for box, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                        d_m = estimate_distance_m(x2 - x1, y2 - y1, src_w, src_h)
                        color = (0, 220, 0) if d_m < 200 else (0, 180, 255)
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
                        cv2.putText(
                            frame,
                            f"{float(conf):.2f} {int(round(d_m))}m",
                            (int(x1), max(20, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                writer.write(resized)
            idx += 1
    finally:
        cap.release()
        writer.release()


def print_metrics_table(res: dict) -> None:
    b0 = res["bands"][BAND_NEAR]
    b1 = res["bands"][BAND_FAR]
    print(f"\n=== Results (conf={res['conf']:.2f}, frames={res['n_frames']}, duration={res['duration_sec']:.1f}s) ===")
    print(f"{'Metric':<34} {'0-200 m':>12} {'200-400 m':>12}")
    print("-" * 60)
    print(f"{'Detection rate TP/(TP+FN)':<34} {b0['detection_rate']:>12.3f} {b1['detection_rate']:>12.3f}")
    print(f"{'Precision TP/(TP+FP)':<34} {b0['precision']:>12.3f} {b1['precision']:>12.3f}")
    print(f"{'False alarms / min (real time)':<34} {b0['false_alarms_per_min']:>12.2f} {b1['false_alarms_per_min']:>12.2f}")
    print(f"{'False alarms / min (FP*60/N)':<34} {b0['false_alarms_per_min_pdf_formula']:>12.2f} {b1['false_alarms_per_min_pdf_formula']:>12.2f}")
    t0 = f"{b0['ttff_sec']:.2f}s" if b0["ttff_sec"] is not None else "N/A"
    t1 = f"{b1['ttff_sec']:.2f}s" if b1["ttff_sec"] is not None else "N/A"
    print(f"{'Time to first detection':<34} {t0:>12} {t1:>12}")
    print(f"{'mAP@0.5':<34} {b0['map50']:>12.3f} {b1['map50']:>12.3f}")
    print(f"{'Counts (TP / FP / FN / GT)':<34} {b0['tp']}/{b0['fp']}/{b0['fn']}/{b0['gt_total']:>3}   {b1['tp']}/{b1['fp']}/{b1['fn']}/{b1['gt_total']:>3}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Range-stratified evaluation and val threshold sweep.")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--split", choices=["val", "eval"], default="val")
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--sweep-conf", action="store_true", help="Sweep conf thresholds on val (forbidden on eval).")
    parser.add_argument("--save-visuals", action="store_true", help="Save eval comparison frames and demo video.")
    args = parser.parse_args()

    if args.sweep_conf and args.split == "eval":
        raise ValueError("Rule 1 violation: confidence sweeping on eval is forbidden. Sweep on --split val.")

    model = YOLO(str(args.weights))
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"Loaded {args.weights} | params={n_params:,} (<500k: {n_params < 500_000})")

    rows = load_manifest_split(args.split)
    records = predict_split(model, rows, imgsz=args.imgsz, device=args.device)

    if args.sweep_conf:
        print("\nConfidence sweep on VAL:")
        print(f"{'conf':>6} | {'DR(0-200)':>9} {'P(0-200)':>9} {'FP/m(0-200)':>11} | {'DR(200-400)':>11} {'P(200-400)':>10} {'FP/m(200-400)':>13}")
        for c in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
            r = score_records(records, conf_threshold=c)
            b0, b1 = r["bands"][BAND_NEAR], r["bands"][BAND_FAR]
            print(
                f"{c:>6.2f} | {b0['detection_rate']:>9.3f} {b0['precision']:>9.3f} {b0['false_alarms_per_min']:>11.2f} | "
                f"{b1['detection_rate']:>11.3f} {b1['precision']:>10.3f} {b1['false_alarms_per_min']:>13.2f}"
            )
    else:
        res = score_records(records, conf_threshold=args.conf)
        print_metrics_table(res)
        out_dir = PROJECT_ROOT / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{args.split}_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        if args.save_visuals and args.split == "eval":
            save_eval_visuals(model, records, args.conf, args.imgsz, args.device, out_dir)
            print(f"\nSaved eval visuals and demo video to {out_dir.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()

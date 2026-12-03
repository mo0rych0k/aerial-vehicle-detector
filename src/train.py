from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(__file__).resolve().parent / "config" / "models"
DATASET_DIR = PROJECT_ROOT / "data" / "yolo_dataset"
COCO_PRETRAINED = PROJECT_ROOT / "weights" / "pretrained" / "yolo11n.pt"

ARCH_MAP = {
    "p34": (MODELS_DIR / "yolo11_p34_sub500k.yaml", False),
    "p234": (MODELS_DIR / "yolo11_p234_sub500k.yaml", False),
    "p34_coco": (MODELS_DIR / "yolo11_p34_coco_sub500k.yaml", True),
    "p234_coco": (MODELS_DIR / "yolo11_p234_coco_sub500k.yaml", True),
}


def build_resolved_dataset_yaml() -> Path:
    """Create a dataset YAML with an absolute path so Ultralytics finds hardlinked train/val cleanly."""
    resolved_yaml = DATASET_DIR / "dataset_resolved.yaml"
    payload = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "vehicle"},
    }
    resolved_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return resolved_yaml


def verify_param_budget(model: YOLO, limit: int = 500_000) -> int:
    n_params = sum(p.numel() for p in model.model.parameters())
    if n_params >= limit:
        raise ValueError(f"Parameter budget exceeded: {n_params:,} >= {limit:,}")
    return n_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a <500k parameter YOLO detector on train/val only.")
    parser.add_argument("--arch", choices=list(ARCH_MAP.keys()), default="p234_coco")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr0", type=float, default=0.0015)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Resume training from a last.pt checkpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Only verify model param count and dataset paths.")
    args = parser.parse_args()

    if args.resume:
        ckpt_path = args.resume.resolve()
        model = YOLO(str(ckpt_path))
        n_params = verify_param_budget(model)
        print(f"Resuming from: {ckpt_path} | params={n_params:,} (< 500,000 OK) | batch={args.batch}")
        if args.dry_run:
            return
        model.train(resume=True, batch=args.batch, imgsz=args.imgsz, device=args.device, workers=0, cache=False)
        return

    model_yaml, use_coco = ARCH_MAP[args.arch]
    dataset_yaml = build_resolved_dataset_yaml()

    model = YOLO(str(model_yaml))
    if use_coco:
        if not COCO_PRETRAINED.exists():
            raise FileNotFoundError(f"COCO pretrained weights missing: {COCO_PRETRAINED}")
        model.load(str(COCO_PRETRAINED))

    n_params = verify_param_budget(model)
    strides = model.model.stride.tolist()
    run_name = args.name or f"{args.arch}_img{args.imgsz}"

    train_imgs = list((DATASET_DIR / "images" / "train").glob("*.jpg"))
    val_imgs = list((DATASET_DIR / "images" / "val").glob("*.jpg"))
    train_lbls = list((DATASET_DIR / "labels" / "train").glob("*.txt"))
    val_lbls = list((DATASET_DIR / "labels" / "val").glob("*.txt"))

    print(f"Architecture : {args.arch} ({model_yaml.name}, coco_transfer={use_coco})")
    print(f"Parameters   : {n_params:,} (< 500,000 OK)")
    print(f"Head strides : {strides}")
    print(f"Dataset      : train={len(train_imgs)} imgs / {len(train_lbls)} lbls, val={len(val_imgs)} imgs / {len(val_lbls)} lbls")

    if args.dry_run:
        return

    train_kwargs = dict(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        seed=args.seed,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name=run_name,
        exist_ok=True,
        optimizer="AdamW",
        lr0=args.lr0,
        cos_lr=True,
        warmup_epochs=3.0,
        mosaic=1.0,
        scale=0.5,
        translate=0.1,
        degrees=10.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        close_mosaic=10,
        cache=False,
        amp=False,
        workers=0,
    )
    if use_coco:
        train_kwargs["pretrained"] = str(COCO_PRETRAINED)
    else:
        train_kwargs["pretrained"] = False

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()

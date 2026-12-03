from __future__ import annotations

import csv
import json
import uuid
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "frames" / "manifest.csv"
LABELS_RAW_DIR = DATA_DIR / "labels_raw"
OUT_DIR = DATA_DIR / "cache" / "label_studio"

LABEL_CONFIG_XML = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="vehicle" background="#00CC44"/>
  </RectangleLabels>
</View>
"""


def yolo_txt_to_ls_results(txt_path: Path, width: int, height: int) -> list[dict]:
    if not txt_path.exists():
        return []
    results = []
    for raw_line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = parts[0], float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        results.append(
            {
                "id": uuid.uuid4().hex[:10],
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "image_rotation": 0,
                "original_width": width,
                "original_height": height,
                "value": {
                    "x": max(0.0, (cx - bw / 2.0) * 100.0),
                    "y": max(0.0, (cy - bh / 2.0) * 100.0),
                    "width": bw * 100.0,
                    "height": bh * 100.0,
                    "rotation": 0,
                    "rectanglelabels": ["vehicle"],
                },
            }
        )
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "label_config.xml").write_text(LABEL_CONFIG_XML, encoding="utf-8")

    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    tasks_by_split: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        split = row["split"]
        frame_rel_from_data = Path(row["frame_path"]).relative_to("data").as_posix()
        stem = Path(row["frame_path"]).stem
        txt_path = LABELS_RAW_DIR / split / f"{stem}.txt"
        results = yolo_txt_to_ls_results(txt_path, int(row["width"]), int(row["height"]))

        tasks_by_split[split].append(
            {
                "data": {"image": f"/data/local-files/?d={frame_rel_from_data}"},
                "predictions": [
                    {
                        "model_version": "yolov8x-worldv2-sahi-c018",
                        "result": results,
                    }
                ],
            }
        )

    for split, tasks in tasks_by_split.items():
        out_json = OUT_DIR / f"{split}_tasks.json"
        out_json.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
        print(f"[{split:<5}] {len(tasks)} tasks -> {out_json.relative_to(PROJECT_ROOT)}")

    print("\nLabel Studio XML config ->", (OUT_DIR / "label_config.xml").relative_to(PROJECT_ROOT))
    print("\nStart Label Studio with local files enabled:")
    print(
        f'LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true '
        f'LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="{DATA_DIR}" '
        f'label-studio start'
    )


if __name__ == "__main__":
    main()

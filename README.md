# Aerial Vehicle Detector (< 500k Parameters)

Lightweight single-class (`vehicle`) aerial detector built under strict `< 500,000` parameter and zero-eval-leakage constraints.

> **Writing & AI note:** This README was drafted, translated into English, and structured by an AI assistant directly from my dictated Ukrainian notes, with only technical/terminology slips corrected and metrics/tables formatted cleanly. Code scaffolding and CV mentoring collaboration are also logged transparently in [`docs/DECISIONS.md`](docs/DECISIONS.md).

- **Shipped weights:** [`weights/best.pt`](weights/best.pt) (`493,083` parameters; `491,163` fused, `5.9 GFLOPs` at `imgsz=800`, `1.3 MB`)
- **Eval demo video:** [`outputs/eval_demo.mp4`](outputs/eval_demo.mp4) (`17 MB`)
- **Decision & experiment log (Ukrainian):** [`docs/DECISIONS.md`](docs/DECISIONS.md)

---

## 1. Data

No ready-made aerial datasets (`VisDrone`, `AU-AIR`, `UAVDT`, etc.) were used. Frames were sampled on a uniform time grid (`src/extract_frames.py`) from five Pexels clips and split strictly **by video clip** (no random frame splitting across clips, avoiding near-duplicate leakage):

| Role | Pexels ID | Resolution | Src FPS | Sampled FPS | Frames | Scene notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `train` | `3405804` | `3840x2160` | 29.97 | 1.0 | 25 | Top-down urban intersection, slow traffic, dense scooters, rising drone |
| `train` | `5382494` | `3840x2160` | 24.00 | 1.5 | 47 | Low-oblique rural/suburban road, sparse traffic |
| `train` | `8968356` | `1920x1080` | 29.97 | 2.0 | 39 | High-altitude highway interchange (main source of `200–400 m` scale) |
| `val` | `8457857` | `3840x2160` | 23.98 | 2.0 | 34 | Oblique highway with trucks/cars covering both near and far ranges |
| `eval` | `15071508` | `2160x3840` | 59.94 | 2.0 | 62 | City highway (twilight/daytime, cars, pickups, semi-trucks, parked cars) |

- **Clip selection (`15071508` & `val` split):** After rejecting the initial replacement for `32179597` (`13722965`, almost single-car traffic filmed below `100 m` with no `200–400 m` coverage), I chose `15071508` because it captures active traffic, camera movement, and vehicles transitioning across both `0–200 m` (`1,216` GT) and `200–400 m` (`1,017` GT); its vertical `9:16` frame is handled via the rotated long axis (`max(W, H) = 3840`). I also moved `8457857` from `train` into `val` so checkpoint selection and confidence tuning could use an independent clip showing both near and far zones at once without touching `eval`.
- **Sampling strategy:** I initially tried spacing frames by vehicle displacement (~`1/3` to `1` car length, ~`1.5–4.5 m`), which generated too many near-duplicate highway frames for manual review. Switching to a fixed time grid gave `2.0 FPS` on fast highways (`8968356`, `8457857`, `15071508`), `1.5 FPS` on the rural road (`5382494`), and a **lower** `1.0 FPS` on the urban intersection (`3405804`) where traffic is mostly stopped or slow (`eval` stays strictly at `2.0 FPS` / `0.5 s` steps for TTFF).

---

## 2. Labels

- **Class definition (`0: vehicle`):** All visible ground vehicles (cars, pickups, vans, coupled semi-trucks, buses, motorcycles/scooters, including parked cars), excluding roadside billboard ads (e.g., truck billboard in `eval`).
- **Auto-labeling setup (`src/autolabel.py`):** Compared `yolo11x.pt` (COCO) vs `yolov8x-worldv2.pt` (`car, pickup truck, truck, bus, van, motorcycle`) + **SAHI** (`GREEDYNMM`, `class_agnostic=True`): `YOLO-World` missed fewer vehicles and gave cleaner off-road masks. Starting manual audit on `eval` (`slice=960`, `conf=0.18`), I realized deleting extra false positives is faster than drawing tiny missed cars from scratch — so we re-ran `train` and `val` (`145` frames) at `slice=640x640`, `overlap=0.25`, `conf=0.12`.
- **How I checked all `207` frames in `Label Studio`:**
  - *Partial occlusion & coupled trucks:* Semi-trucks + trailers were boxed as one `vehicle`; cars under trees or roofs stayed single boxes whenever clear parts (wheels, hood, windshield) were visible.
  - *Two-wheelers, shadows & fatigue drift:* Tiny distant two-wheelers were often indistinguishable (bicycle vs scooter), so a few were boxed early on and mostly skipped later; ground shadows were trimmed (in hindsight, keeping shadows on sunny frames may help a separate two-wheeler class). Under time pressure toward the end of the audit, edges in dark shadows got slightly looser.
  - *Nested boxes on diagonal trucks:* Diagonal highway semi-trucks forced large axis-aligned boxes that overlapped adjacent lanes, so smaller cars next to them ended up inside a truck box as nested labels.
  - *Distant highway specks (`> 400 m`):* On `8968356` (`1080p`), far highway cars shrink to tiny dots; whenever pre-labels clearly sat on the road as real vehicles (`230` `> 400 m` boxes in `train`, `47` in `eval`), I kept them rather than deleting them (`evaluate.py` treats `> 400 m` GT boxes as an ignore band outside target metrics).
  - *Workflow takeaway:* Sequential frame review showed that propagating/copying boxes from frame `t` to `t+1` and adjusting offsets would save substantial manual work on slow traffic.
- **Manual diff counts** (`src/export_label_studio.py`, Hungarian matching `IoU >= 0.30`, unchanged `IoU >= 0.995`):

| Split | Frames | Raw boxes | Clean boxes | Unchanged | Fixed | Added | Removed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 111 | 2,468 | 2,585 | 2,122 | 60 | 403 | 286 |
| `val` | 34 | 860 | 846 | 725 | 61 | 60 | 74 |
| `eval` | 62 | 1,934 | 2,280 | 1,790 | 16 | 474 | 128 |
| **Total** | **207** | **5,262** | **5,711** | **4,637** | **137** | **937** | **488** |

---

## 3. Training

- **Cutting `YOLO11n` below 500k params (`src/config/models/yolo11_p234_coco_sub500k.yaml`):**
  - Baseline `YOLO11n` (`nc=80`) has `2,624,080` parameters, ~60% (`1.58M`) of which sit in `P5` (`stride 32`) + `C2PSA`.
  - **Changes made:** Removed `P5` (`stride 32`, too coarse for small aerial vehicles) and `C2PSA` (which triggers `ZeroDivisionError` when channels narrow below 64), kept `YOLO11n` backbone layers `0..6` (`width=0.25, depth=0.50`, `309,600` params) to transfer **140/343 COCO-pretrained tensors** from `yolo11n.pt`, and built a slim `P2/4, P3/8, P4/16` neck (`64/96` channels) + 1-class `Detect` head.
  - **Final parameter count:** **`493,083`** (`491,163` fused, `5.9 GFLOPs` at `800x800`).
- **Training setup (`src/train.py`):** `imgsz=800`, `AdamW` (`lr0=0.0015`, cosine decay), `60` epochs on Apple M1 Pro (`mps`), `mosaic=1.0` (`close_mosaic=10`), `scale=0.5`, `degrees=10.0`, `fliplr=0.5`, `flipud=0.0` (disabled for horizon scenes). Resumed from epoch 44 with `batch=2` after an MPS OOM at `batch=4`. Best checkpoint selected on `val` at Epoch 49 (`val/mAP50 = 0.241`, `P = 0.328`, `R = 0.338`).
- **What we decided NOT to do:**
  - *Training from scratch:* stopped an initial scratch `p34` run at epoch 22 (`val/mAP50 = 0.0165`) in favor of COCO backbone transfer.
  - *Multi-class training:* avoided splitting rare trucks/buses/motorcycles under `< 500k` capacity on 111 training frames.
  - *Grayscale conversion / static ROI masking:* skipped because chromatic contrast helps separate tiny dark cars from asphalt, and drone cameras move continuously.
  - *SAHI at inference:* kept single-pass `800x800` inference for realistic onboard latency.

---

## 4. Eval Setup

- **Zero Eval Leakage:** `eval` was never used to select architecture, epoch/checkpoint, `imgsz`, or confidence threshold.
- **Threshold selection on `val`:** Swept `conf` in `[0.10..0.50]` on `val` (`src/evaluate.py --split val --sweep-conf`) and locked **`conf = 0.15`** (`val` `0–200 m`: `DR=0.166, P=0.387`; `200–400 m`: `DR=0.500, P=0.449`) to avoid starving `0–200 m` recall while keeping `50%` recall at `200–400 m`.
- **Distance model (`src/distance.py`):** Pinhole projection $f_{\text{px}} = \frac{\max(W_{\text{img}}, H_{\text{img}})}{2 \tan(\text{FOV}/2)}$ and $d = \frac{L_{\text{ref}} \cdot f_{\text{px}}}{\max(w_{\text{px}}, h_{\text{px}})}$, assuming:
  - $\text{FOV} = 78^\circ$ along the long edge (`3840 px` for `eval`, treating portrait `9:16` as a 90°-rotated wide sensor);
  - $L_{\text{ref}} = 4.5\text{ m}$ (average passenger car length — note: semi-trucks underestimate distance, motorcycles overestimate it).
- **Eval range coverage:** `1,216` GT boxes in `0–200 m` and `1,017` in `200–400 m` (plus `47` boxes estimated `> 400 m`, excluded from both bands).
- **Matching:** Global per-frame greedy IoU matching (`IoU >= 0.50`), assigning matched `TP` and `FN` to the GT box's band (preventing boundary double-penalties at `200 m`) and unmatched `FP` to the predicted box's band. Because `eval` is sampled at `2.0 FPS` (`62` frames over `31.0 s`), both real-time `FP * 60 / duration_sec` and the literal PDF formula `FP * 60 / N_frames` are reported.

---

## 5. Results (`eval`, `conf = 0.15`, `62` frames)

| Metric | `0–200 m` | `200–400 m` |
| :--- | :---: | :---: |
| **Detection rate** `TP / (TP + FN)` | **0.118** (`143 / 1,216`) | **0.130** (`132 / 1,017`) |
| **Precision** `TP / (TP + FP)` | **0.704** (`143 / 203`) | **0.478** (`132 / 276`) |
| **False alarms / min** (`FP × 60 / 31.0 s`) | 116.13 (`60` FP) | 278.71 (`144` FP) |
| **False alarms / min** (literal `FP × 60 / N_frames`) | 58.06 | 139.35 |
| **Time to first detection** | **0.00 s** | **0.00 s** |
| **mAP@0.5** (bonus) | **0.217** | **0.171** |

- **Error analysis & practical takeaway:** Precision in `0–200 m` reaches `0.704` (`0` false positives triggered on the truck billboard in `eval`), while `Detection rate` drops mainly due to: (1) removing `P5/32` and keeping `P4/16` as the deepest head shrank the receptive field, causing the detector to box only the **cab** of long semi-trucks rather than the full trailer (`IoU < 0.50`, penalized as both `FN` and `FP`), and (2) dense twilight parked cars tucked between houses at `3840 -> 800` scale. Refreshing university NN/pattern-recognition theory while trimming `YOLO11n` with the LLM assistant made this trade-off very concrete when inspecting the predictions.
- **Visual samples (`GT = green`, `Pred = cyan`):**

| `t = 0.0 s` | `t = 10.0 s` | `t = 20.5 s` | `t = 30.5 s` |
| :---: | :---: | :---: | :---: |
| ![t0](outputs/eval_frames/15071508_f000000_compare.jpg) | ![t10](outputs/eval_frames/15071508_f000600_compare.jpg) | ![t20](outputs/eval_frames/15071508_f001229_compare.jpg) | ![t30](outputs/eval_frames/15071508_f001829_compare.jpg) |

- **Full inference video (`eval_demo.mp4`, `17 MB`):** [`outputs/eval_demo.mp4`](outputs/eval_demo.mp4) (2.5x GIF preview below, green = `0–200 m`, orange = `200–400 m`):

<img src="outputs/eval_demo.gif" width="240" alt="Eval demo preview (2.5x speed)" />

---

## 6. What Next & AI Disclosure

**Next steps:**
1. **Architecture & scale comparison:** Keep this first `<500k` `YOLO11` model as the repository baseline, and benchmark alternative lightweight architectures / a slim `P5/32` head (or tiled `640x640`) to eliminate cab-only truck predictions without losing `200–400 m` reach.
2. **Broader dataset:** Expand beyond 3 training clips to cover diverse weather and seasons (winter snow, rain, twilight), different surfaces (including gravel roads), camera angles, and vehicle colors.
3. **Subclasses & Oriented Bounding Boxes (`OBB`):** Split `vehicle` into `car`, `two-wheeler`, and `truck` for class-specific $L_{\text{ref}}$ distance estimation (instead of one `4.5 m` constant), and move from axis-aligned rectangles to rotated `OBB` boxes (`YOLO-OBB`) so diagonal semi-trucks do not swallow adjacent cars.
4. **Temporal motion & annotation propagation:** Pair the detector with camera-motion-compensated differencing / tracking (`BoT-SORT` / `GMC`) to catch tiny moving targets and cut single-frame false alarms, plus tracking-assisted propagation (`CVAT` / `SAM 2`) to speed up video labeling.
5. **Edge hardware benchmark (`Orange Pi`):** Export to `ONNX`/`NCNN` (`FP16`/`INT8`) and test real FPS, memory usage, and input resolution trade-offs on my `Orange Pi` (`2 GB RAM`) board.

**AI disclosure:** Built collaboratively with an LLM coding/mentoring assistant (used for explaining CV concepts, scaffolding utility scripts in `src/`, and reviewing code/configs). Frame auditing across all `207` frames (`5,711` final clean boxes in Label Studio), video/split choices, and engineering decisions were performed directly and logged transparently in [`docs/DECISIONS.md`](docs/DECISIONS.md) (in Ukrainian).

---

## Reproducing the Pipeline

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r pyproject.toml

# 1. Extract frames (requires raw videos under data/raw_videos/{train,val,eval}/)
.venv/bin/python src/extract_frames.py

# 2. Autolabel & Label Studio round-trip
.venv/bin/python src/autolabel.py --mode run
.venv/bin/python src/prepare_label_studio.py
# (Audit in Label Studio -> export JSON -> convert via src/export_label_studio.py)

# 3. Audit distance bands & train <500k model
.venv/bin/python src/distance.py
.venv/bin/python src/train.py --arch p234_coco

# 4. Sweep conf on val & run final eval
.venv/bin/python src/evaluate.py --weights weights/best.pt --split val --imgsz 800 --sweep-conf
.venv/bin/python src/evaluate.py --weights weights/best.pt --split eval --imgsz 800 --conf 0.15 --save-visuals
```

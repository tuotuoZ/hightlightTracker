# Basketball Shot Tracker

Offline desktop application that processes recorded basketball game videos and outputs structured shot statistics (make/miss, 2PT/3PT, shooter ID, timestamp).

**Camera**: Fixed half-court side view (iPhone 1080p / DJI 2K)
**GPU**: RTX 5080 (CUDA)

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- CUDA 12.x drivers (for RTX 5080)
- FFmpeg on PATH (for video I/O)

### 2. Install

```bash
git clone <your-repo>
cd basketball-tracker

# Create venv (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install PyTorch with CUDA first (match your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install the package + dev tools
pip install -e ".[dev]"

# Optional: RF-DETR backend
pip install -e ".[rfdetr]"

# Optional: GUI (PySide6)
pip install -e ".[gui]"
```

### 3. Run on a video

```bash
bball-tracker process-video path/to/game.mp4 --output-dir outputs/
```

A window will open asking you to **click 4 court reference points** for homography calibration (left baseline corner → right baseline corner → left half-court corner → right half-court corner), then press **ENTER**.

Output files:
- `outputs/game_shots.csv`
- `outputs/game_shots.json`

---

## CLI Reference

```
bball-tracker process-video [OPTIONS] VIDEO_PATH

Options:
  -o, --output-dir PATH         Output directory [default: outputs]
  --detector [yolo|rfdetr]      Detection backend [default: yolo]
  --model-path PATH             Custom weights (.pt file). Default: downloads yolov8m.pt
  --league [nba|fiba]           3PT arc distance (NBA 7.24m / FIBA 6.75m) [default: nba]
  --conf-threshold FLOAT        Detection confidence threshold [default: 0.35]
  --debug-video PATH            Write debug overlay video to this path
  --skip-calibration            Skip court calibration (shot type will be 'unknown')
```

### Examples

```bash
# Use RF-DETR backend with custom weights
bball-tracker process-video game.mp4 --detector rfdetr --model-path models/bball_rfdetr.pt

# FIBA rules, low confidence threshold, write debug video
bball-tracker process-video game.mp4 --league fiba --conf-threshold 0.25 --debug-video debug.mp4

# Quick run without calibration (no 2PT/3PT classification)
bball-tracker process-video game.mp4 --skip-calibration
```

---

## Output Format

### CSV (`*_shots.csv`)

```
timestamp,player,shot_type,result,frame_idx
12.433,Player1,3PT,miss,373
28.900,Player2,2PT,make,867
```

### JSON (`*_shots.json`)

```json
[
  {
    "frame_idx": 373,
    "timestamp_s": 12.433,
    "player_id": "Player1",
    "shot_type": "3PT",
    "result": "miss",
    "shooter_bbox": {"x1": 810, "y1": 200, "x2": 880, "y2": 420},
    "ball_trajectory_pts": [{"cx": 850.0, "cy": 390.0}, ...]
  }
]
```

---

## Project Structure

```
basketball-tracker/
├── pyproject.toml
├── README.md
├── data/                        # sample clips, annotations (gitignored)
├── models/                      # downloaded weights (gitignored)
├── outputs/                     # csv/json results (gitignored)
├── src/
│   └── bball_tracker/
│       ├── cli.py               # entry point: bball-tracker process-video
│       ├── pipeline.py          # orchestrates all stages
│       ├── config.py            # Pydantic config model
│       │
│       ├── detection/
│       │   ├── base.py          # DetectorBase ABC
│       │   ├── yolo_backend.py  # YOLOv8/v11 (Ultralytics)
│       │   ├── rfdetr_backend.py# RF-DETR (Apache-2.0)
│       │   └── result.py        # BBox, DetectionResult dataclasses
│       │
│       ├── tracking/
│       │   ├── tracker.py       # ByteTrack wrapper (BoxMOT)
│       │   └── player_id.py     # stable Player1..N labeling
│       │
│       ├── court/
│       │   ├── calibration.py   # 4-point homography (pixel → meters)
│       │   ├── geometry.py      # 3PT arc / 2PT classification
│       │   └── rim_detector.py  # first-N-frames rim localization
│       │
│       ├── events/
│       │   ├── ball_state.py    # trajectory buffer + FSM
│       │   ├── shot_detector.py # shot attempt trigger
│       │   └── shot_classifier.py # make/miss + 2PT/3PT
│       │
│       ├── output/
│       │   ├── csv_writer.py
│       │   └── json_writer.py
│       │
│       └── gui/                 # Phase 3 (PySide6) — stubs only
└── tests/
    ├── test_detection.py        # BBox / DetectionResult
    ├── test_shot_detector.py    # Ball FSM state transitions
    └── test_geometry.py         # 2PT/3PT geometry
```

---

## How It Works

### Detection
Both backends expose a common `DetectorBase.detect(frame) -> DetectionResult` interface.
- **YOLO** (default): uses `yolov8m.pt` from Ultralytics. Detects `person` + `sports ball` out of the box. Fine-tune on basketball data to add `rim` class.
- **RF-DETR**: Roboflow's Apache-2.0 DETR variant. Requires fine-tuned weights.

### Tracking
ByteTrack (via BoxMOT) assigns numeric IDs to players each frame. `PlayerIDManager` maps those to stable `Player1`, `Player2`, ... labels across the video.

### Rim Detection
Runs detection on the first 30 frames, averages all `rim` bounding boxes, locks in a static `rim_region` for the whole video.

### Court Calibration
Interactive 4-point click UI on the first frame. Computes a homography matrix H (image pixels → court meters). Used to classify 2PT vs 3PT by projecting the shooter's feet position to court coordinates.

### Ball Trajectory FSM

```
UNKNOWN → RISING → PEAK → FALLING → EVALUATED
```

- **RISING**: ball Y decreases (moves up on screen) for N consecutive frames
- **PEAK**: Y starts increasing after RISING
- **FALLING**: Y consistently increasing toward rim
- **EVALUATED**: shot attempt emitted, FSM resets

### Shot Classification
- **Make**: ball crosses rim Y and continues ≥30px below within 45 frames
- **Miss**: timeout expires without make condition
- **2PT/3PT**: project shooter feet → court coords → compare distance to 3PT arc radius

---

## Model Training (Phase 2)

### Dataset
Collect 500–1000 labeled frames with three classes: `person`, `ball`, `rim`.

Recommended sources:
- [Roboflow Basketball Detection datasets](https://universe.roboflow.com) (filter by CC license)
- Annotate your own clips with [Label Studio](https://labelstud.io/) or Roboflow Annotate

### YOLO Fine-tuning

```bash
# Export dataset from Roboflow in YOLOv8 format, then:
yolo train \
  data=data/bball.yaml \
  model=yolov8m.pt \
  epochs=100 \
  imgsz=1280 \
  batch=16 \
  device=0

# Copy best weights
cp runs/detect/train/weights/best.pt models/bball_yolo.pt
```

Use the fine-tuned model:
```bash
bball-tracker process-video game.mp4 --model-path models/bball_yolo.pt
```

### RF-DETR Fine-tuning

```bash
pip install rfdetr
python - <<'EOF'
from rfdetr import RFDETRBase
model = RFDETRBase()
model.train(dataset_dir="data/bball_coco/", epochs=50, batch_size=8)
EOF
```

---

## Development

```bash
# Run tests
pytest tests/ -v

# Lint
ruff check src/ tests/

# Type check
mypy src/
```

### Running Tests (no GPU needed)

The unit tests for geometry and FSM logic have no external dependencies — they run with standard numpy/pytest only:

```bash
pytest tests/test_geometry.py tests/test_shot_detector.py tests/test_detection.py -v
```

---

## Development Phases

| Phase | Status | Description |
|-------|--------|-------------|
| 1 | ✅ Done | Project scaffold, detection interface, YOLO backend, CLI skeleton |
| 2 | ✅ Done | ByteTrack integration, Player IDs, rim detection, court calibration |
| 3 | ✅ Done | Ball FSM, shot attempt detection, make/miss + 2PT/3PT classification |
| 4 | ✅ Done | CSV/JSON output, debug video overlay, end-to-end pipeline |
| 4b | 🔲 TODO | Fine-tune YOLO on basketball data; integrate RF-DETR |
| 5 | 🔲 TODO | ONNX / TensorRT export; benchmark ≥30 FPS on RTX 5080 |
| 6 | 🔲 TODO | PySide6 GUI: video player, overlay, player ID rename, export |

---

## Next Steps (on GPU machine)

1. **Install dependencies** (see Quick Start above)
2. **Verify detection** on a sample clip:
   ```bash
   bball-tracker process-video sample.mp4 --skip-calibration --debug-video debug.mp4
   # Review debug.mp4 — check player/ball boxes look correct
   ```
3. **Collect training data** — annotate 500+ frames with `person`, `ball`, `rim`
4. **Fine-tune YOLO** (see Model Training section)
5. **Run full pipeline** with calibration and fine-tuned weights
6. **Tune FSM parameters** in `Config` (`rising_min_frames`, `make_timeout_frames`, etc.) to match your camera angle and frame rate

---

## Configuration Reference

All parameters live in `src/bball_tracker/config.py` (Pydantic model):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `detector` | `"yolo"` | Backend: `"yolo"` or `"rfdetr"` |
| `conf_threshold` | `0.35` | Detection confidence cutoff |
| `league` | `"nba"` | 3PT arc: `"nba"` (7.24m) or `"fiba"` (6.75m) |
| `rim_detection_frames` | `30` | Frames used to average rim position |
| `trajectory_buffer_frames` | `60` | Ball position history length |
| `rising_min_frames` | `5` | Consecutive frames ball must rise to trigger FSM |
| `peak_window_frames` | `3` | Window to detect apex |
| `make_below_rim_px` | `30` | Pixels below rim Y to confirm make |
| `make_timeout_frames` | `45` | Frames after attempt before declaring miss |

---

## License

MIT

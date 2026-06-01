# Math Grader System

An end-to-end math equation detection, recognition, and auto-grading system powered by **YOLOv11-OBB + PaddleOCR + SymPy**. Designed for exam paper scanning, homework grading, and similar scenarios — it locates equations in images, extracts text via OCR, and judges correctness through symbolic computation.

## Project Structure

```
.
├── main.py                      # Core engine: MathGraderSystem (detection + OCR + grading)
├── evaluate_ultra.py            # Batch evaluation: performance metrics (Precision/Recall/F1/OCR Acc)
├── check_recall.py              # Recall checker: identify missed detections
├── extract_test.py              # Test set JSON builder: extract test subset from full annotations
├── clean_json.py                # JSON data cleaning (dedup, validation)
├── clean_json2.py               # JSON data cleaning (enhanced)
├── find_json_data.py            # JSON data lookup utility
├── debug_compare.py             # Debug comparison script
├── performance_report.txt       # Sample performance report
├── 模型出错范例                   # Known failure cases log
│
├── my_yolo_project/             # YOLO training & data processing
│   ├── train.py                 # YOLOv11 object detection training
│   ├── train2.py                # YOLOv11-OBB oriented bounding box training
│   ├── divide.py                # Dataset splitting (train/val/test)
│   ├── divide2.py               # Dataset splitting (OBB-aware)
│   ├── datapreprocessing.py     # Image preprocessing (denoise/deskew/binarize)
│   ├── datapreprocessing2.py    # Image preprocessing (enhanced)
│   ├── convert_to_obb.py        # Label format conversion (xyxy → OBB)
│   ├── inference_pipeline.py    # Inference + crop pipeline
│   ├── prune_yolo.py            # YOLO model pruning
│   ├── basic_app.py             # Gradio basic web app
│   └── advanced_app.py          # Gradio advanced web app
│
├── my_project/                  # Streamlit web frontend
│   ├── app.py                   # Streamlit entry point
│   ├── core_logic.py            # Business logic
│   └── requirement.txt          # Dependencies
│
├── PaddleOCR/                   # PaddleOCR models & tools
│   ├── scan.py                  # Document scan preprocessing
│   ├── croping.py               # Cropping utility
│   ├── align_paddle_data.py     # Data alignment
│   ├── clean.py                 # Data cleaning
│   ├── ppocr/                   # OCR dictionary configs
│   └── inference/               # Inference models
│
└── 原始版本脚本/                  # Historical script backups
    ├── main脚本/
    ├── evaluate脚本/
    └── 清理json文件脚本/
```

## Pipeline

```
┌──────────────┐    ┌───────────────┐    ┌──────────────┐    ┌──────────────┐
│  YOLOv11-OBB │ →  │  PaddleOCR    │ →  │    SymPy     │ →  │   Result     │
│  Localization │    │  Recognition  │    │   Grading    │    │  ✅ / ❌     │
└──────────────┘    └───────────────┘    └──────────────┘    └──────────────┘
```

1. **YOLOv11-OBB** — Oriented bounding box detection for rotated equation regions
2. **Perspective correction** — `crop_and_rectify()` warps rotated regions to horizontal text
3. **PaddleOCR** — `SVTR_LCNet` model for math formula recognition
4. **Regex filtering** — Filters out non-equations (no "=", non-binary operations)
5. **SymPy grading** — Symbolic math engine computes LHS - RHS to determine correctness

## Quick Start

### Requirements

- Python 3.10+
- CUDA (optional, for GPU acceleration)

### Install Dependencies

```bash
# Core
pip install ultralytics paddleocr paddlepaddle opencv-python sympy
# Web apps
pip install streamlit gradio
# Utilities
pip install numpy shapely matplotlib
```

### Single Image Inference

```python
from main import MathGraderSystem

system = MathGraderSystem(
    yolo_path="my_yolo_project/runs/obb/train2/weights/best.pt",
    ocr_model_dir="PaddleOCR/inference/math_rec",
    ocr_dict_path="PaddleOCR/ppocr/utils/dict/my_dict.txt"
)

system.run("test_image.jpg")
```

### Batch Evaluation

```python
from evaluate_ultra import evaluate_system

evaluate_system(
    system=system,
    json_path="PaddleOCR/dataset/test_set_labels-final.json",
    images_dir="PaddleOCR/dataset/images"
)
```

Outputs:
- `performance_report.txt` — Text report (Precision / Recall / F1 / OCR Acc / Grading Acc)
- `eval_charts.png` — Visualization charts

### Launch Web Interface

```bash
# Streamlit version
cd my_project
streamlit run app.py
```

## Metrics

| Metric | Description |
|--------|-------------|
| **Precision** | Ratio of correctly matched predictions among all predictions |
| **Recall** | Ratio of ground-truth boxes that were detected |
| **F1 Score** | Harmonic mean of Precision and Recall |
| **OCR Accuracy** | Ratio of perfectly matched OCR text (among matched pairs) |
| **Grading Accuracy** | Ratio of correct grading decisions (among matched pairs) |

## Grading Rules

| Rule | Example | Result |
|------|---------|--------|
| No equals sign | `1+2` | Skipped (not an equation) |
| Non-binary operation | `-5=...` | Skipped (filtered) |
| Correct | `3×4=12` | ✅ |
| Incorrect | `3×4=11` | ❌ (expected: 12) |
| Decimal | `1÷2=0.5` | ✅ |
| Fraction | `2+1/3=7/3` | ✅ |

## Data Preparation

### Annotation Format

Labeled with [Label Studio](https://labelstud.io/), exported as JSON:

```json
{
  "type": "rectanglelabels",
  "value": {
    "x": 10.0, "y": 10.0,
    "width": 80.0, "height": 10.0
  },
  "meta": {
    "text": ["1+2=3"]
  }
}
```

### Dataset Splitting

```bash
cd my_yolo_project
python divide.py  # 80% train / 10% val / 10% test
```

### Image Preprocessing

```bash
python my_yolo_project/datapreprocessing.py  # denoise / deskew / binarize + label sync
```

## Known Issues

- Decimal point recognition is unstable (image 108)
- Erased/marked digits cause errors (image 112)
- Poor handwriting lowers accuracy (image 111)
- Negative numbers misrecognized (image 121)
- Excessive skew causes distortion (image 239)

See `模型出错范例` for details.

## Tech Stack

- [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) — Rotated object detection
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — OCR text recognition (SVTR_LCNet)
- [SymPy](https://www.sympy.org/) — Symbolic math engine
- [OpenCV](https://opencv.org/) — Image processing & perspective correction
- [Streamlit](https://streamlit.io/) / [Gradio](https://www.gradio.app/) — Web interfaces

## License

MIT License

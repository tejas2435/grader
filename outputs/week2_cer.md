# Week 2 Preprocessing, Layout & CER Report (Handwritten Accuracy Tuned)

## 1. Real Sample Sheet Run (`data/sheets/sample_01.jpg`)
- **Preprocess (`src/preprocess.py`):**
  - Canvas expanded 1.2x: `(595, 421, 3)` -> `(714, 505, 3)`
  - Multi-color highlighter suppression (Red/Green/Pink channel selective recovery) cleanly removed yellow highlight over headings (`V.IMP`, `SOFTWARE CHARACTERISTIC`, `Characteristic of h/w or s/w...`) while preserving underlying pen ink.
  - Flat-field illumination normalization + CLAHE + tilt-tolerant stroke-preserving ruled-line removal:
    - Laplacian variance: `1332.5`
    - Normalized gray std: `31.24`, contrast span (p95 - p5): `92.0`
    - `low_quality`: `False`
- **Layout (`src/layout.py`):**
  - `margin_x`: `60`, `columns`: `[(60, 505)]`
  - **Diagram isolation:** `1` figure region detected (`[64, 371, 226, 471]`, the `S/W Life` bathtub curve), `0` false positives on handwritten text paragraphs.
  - **Handwritten line extraction:** `18` padded text-line crops extracted to `outputs/sample_01_lines/` (diagram masked out; vertical padding `22%` preserves ascenders/descenders).
  - Visual inspection outputs: `outputs/sample_01_clean_binary.jpg`, `outputs/sample_01_debug.jpg`.

## 2. Unit & Guard Tests (`tests/test_stage2.py`)
- **Passing:** `7 / 7` (`10 / 10` total with `tests/test_schema.py`)

## 3. CER & Script Router Accuracy (Blocked — Not Measured)
- **Sheets processed with full OCR:** `1` preprocess/layout/line-crop only (`sample_01.jpg`); `0 / 50` full OCR JSON (blocked on missing `paddleocr==2.7.3`, `transformers==4.28.0`, `jiwer`, and remaining `49` sheets + `30` `data/ocr_ground_truth/` transcripts).
- **CER printed:** `NOT MEASURED`
- **CER handwritten:** `NOT MEASURED`
- **Script router accuracy (50 mixed lines):** `NOT MEASURED`

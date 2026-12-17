# PLAN.md — 6-Week Execution Plan

## Goal
Automated subjective answer-sheet evaluation system for **Software Engineering** (Indian engineering university — AKTU / VTU / Mumbai University pattern).
- Input: scanned answer sheet image
- Output: marked result JSON with per-question marks, criterion-wise justification, verbatim evidence quotes, and confidence score.
- Scope: grades TEXT portion of answers; diagrams are flagged for manual review and never graded.

---

## Stage 0 — Preflight (Gate 0)
- Create project folder structure (`grader/`).
- Write `verify_env.py` importing `cv2, numpy, paddleocr, transformers, torch, sympy, pint, rapidfuzz, pydantic, jiwer`.
- Run `python verify_env.py` and verify environment.
- Create `AGENTS.md`, `PLAN.md`, `README.md`, `requirements.txt`.
- Initialize git repository and commit scaffold.

## Stage 1 — Week 1: Foundation (Gate 1)
- Implement `src/schema.py` (Pydantic v2 `SERubric` and sub-models with mark-sum validator).
- Create 5 sample SE rubrics in `data/rubrics/SE_Q*.json` (`SE_Q1`, `SE_Q3`, `SE_Q4`, `SE_Q9`, `SE_Q14`).
- Implement `tests/test_schema.py` (5/5 passing).
- Implement `src/se_glossary.py` (>= 40 SE terms & acronyms).
- Run PaddleOCR baseline on `data/sheets/sample_01.jpg` and TrOCR on `data/sheets/hand_line_01.jpg` (if present); record to `outputs/week1_baseline.md`.
- Create `data/gold_scores.csv` template.

## Stage 2 — Week 2: Preprocessing + Layout + Transcription (Gate 2)
- `src/preprocess.py`: HoughLines deskew (1.2x canvas), adaptive binarization, ruled-line removal, low-quality flag.
- `src/layout.py`: `pyzbar` barcode ID, margin question segmentation, column detection, page ordering, cross-page stitching, blank region detection, figure crop + `diagram_region` flagging.
- `src/script_router.py`: PaddleOCR `en`/`ch` comparison -> `latin` / `devanagari` / `unknown` routing.
- `src/transcribe.py`: PaddleOCR line detection, TrOCR handwriting cascade, agreement/disagreement confidence rules, strikeout exclusion, sup/sub detection, full token schema.
- Measure CER via `jiwer` on 30 sheets (printed vs handwritten separately) -> `outputs/week2_cer.md`.
- **Fallback F1:** If printed CER > 15% or handwritten CER > 25% (or CER > 20%), activate printed-only MVP and flag handwriting.

## Stage 3 — Week 3: Grading Engine (Gate 3)
- `src/grade.py`:
  - Claim extraction (temp=0, seed=42, JSON schema, pydantic max 2 retries).
  - NLI verification (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, 200-word chunks, max entailment).
  - Locked grading decision table + `rapidfuzz.fuzz.ratio >= 90` evidence gate.
  - `src/table_extract.py` / comparison table property-pair grading.
  - Diagram manual flagging (`diagram_present`, `DIAGRAM_MISSING` without deduction).
- Assertion test (`tests/test_grading.py`) for contradiction non-averaging.
- Run on 30 gold sheets -> QWK in `outputs/week3_qwk.md`.
- **Fallback F2:** If QWK < 0.50 after 2 tuning iterations, drop LLM and use BERTScore + keyword rules.

## Stage 4 — Week 4: STEM Verifier + Integrity + Determinism (Gate 4)
- `src/verify.py`: `sympy` verifiers for COCOMO, Function Point, and Cyclomatic Complexity.
- Error Carried Forward (ECF) algorithm + OCR-disagreement fairness rule.
- Integrity sanitizer (prompt injection regex detection, `<student_answer untrusted="true">` isolation).
- Determinism locks (`temp=0`, `seed=42`, version tracking, double-run check).
- Test fixtures in `tests/test_ecf.py` (30 ECF, 20 alternative methods, 10 injections, 20 double-runs) -> `outputs/week4_ecf.md`.
- **Fallback F3:** If ECF broken, prototype on 1 question type and log `ecf_skipped`.

## Stage 5 — Week 5: Integration + UI + Calibration + Test Suite (Gate 5)
- `src/evaluate.py`: `evaluate(image_path: str) -> dict` working standalone first.
- FastAPI wrapper (`POST /evaluate`, `GET /result/{job_id}`), Celery + Redis batch queue, minimal React UI, WeasyPrint result PDF.
- `tests/test_cbse_taxonomy.py`: I1–I27 error-taxonomy guard activation tests (target >= 20/27).
- Isotonic calibration (`IsotonicRegression`, 70/30 split) + confidence formula (`<0.5` QUARANTINE, `0.5-0.7` low_confidence) -> `outputs/week5_calibration.md`.
- **Fallback F4:** If < 15/27 taxonomy tests pass, cut diagrams (I15) and chemistry (I17), document as limitations.

## Stage 6 — Week 6: Validation + Delivery (Gate 6)
- Held-out evaluation on 50 unseen sheets (NO tuning after seeing results).
- Latency, TrOCR invocation rate, and LLM cost per sheet (target <= Rs 3/sheet self-hosted).
- Ablation table (PaddleOCR-only | TrOCR-only | Cascade) with CER + QWK.
- Honest I1–I27 results table + final report in `outputs/week6_final.md`.
- End-to-end demo (< 60 sec) + code cleanup + `README.md` + `requirements.txt`.

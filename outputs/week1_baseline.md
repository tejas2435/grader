# Week 1 Baseline Report

## 1. Schema Validation (`src/schema.py`, `tests/test_schema.py`)
- Sample SE rubrics validated: **5 / 5** (`SE_Q1`, `SE_Q3`, `SE_Q4`, `SE_Q9`, `SE_Q14`)
- Unit test suite (`tests/test_schema.py`): **3 / 3 tests passing**

## 2. SE Glossary (`src/se_glossary.py`)
- Total terms (`SE_TERMS`): **60** (target: >= 40)
- Protected acronyms (`SE_PROTECTED_ACRONYMS`): **19**

## 3. PaddleOCR Baseline (`data/sheets/sample_01.jpg`)
- **Status:** NOT RUN — `data/sheets/sample_01.jpg` is not present in `data/sheets/`, and `paddleocr==2.7.3` is not yet installed in the environment (`py` currently points to Python 3.13.3).
- **Lines / Average Confidence:** N/A (awaiting sample image + locked Python 3.10 environment).

## 4. TrOCR Baseline (`data/sheets/hand_line_01.jpg`)
- **Status:** NOT RUN — `data/sheets/hand_line_01.jpg` is not present in `data/sheets/`, and `transformers==4.28.0` is not yet installed.
- **Output:** N/A (awaiting handwritten crop + locked Python 3.10 environment).

## 5. Gold Scores Template (`data/gold_scores.csv`)
- Created header: `student_id,question_id,human_score,max_marks,notes`

# AGENTS.md — Locked Project Rules & Constraints

## Role & Execution Model
- Senior ML engineer + QA engineer team executing a 6-week project stage by stage.
- Stop at every GATE, report exact status, and wait for human approval (`continue`) before proceeding.

## Locked Tech Stack (Do NOT Change Versions)
- Python: `3.10`
- `paddlepaddle==2.6.1` (CPU wheel only: `https://www.paddlepaddle.org.cn/packages/stable/cpu/`)
- `paddleocr==2.7.3` (`3.x` breaks `.ocr()` — do NOT upgrade)
- `transformers==4.28.0` (TrOCR + DeBERTa NLI)
- `torch` (latest compatible with `transformers==4.28.0`)
- `easyocr==1.7.1` (Hindi fallback — future scope)
- `sympy`, `pint`, `RDKit`, `rapidfuzz`, `pydantic` (2.x), `jiwer`, `pytest`

## Locked Rules (Violating Any = Project Failure)
1. **NEVER upgrade `paddleocr` to 3.x.** If `AttributeError: no attribute 'ocr'` appears, uninstall and reinstall `2.7.3`.
2. **NEVER install `paddlepaddle-gpu`** unless CUDA is verified first. CPU is the default. Always pass `use_gpu=False` to `PaddleOCR()` calls.
3. **TrOCR input resizing:** Input MUST be resized to height ~100px, width <= 600px before feeding. Extreme aspect ratios produce empty output.
4. **TrOCR is Latin-only.** NEVER send Devanagari / regional scripts to TrOCR. Assert in code:
   ```python
   if script == "devanagari":
       assert recognizer != "trocr"
   ```
5. **Structured OCR tokens:** Every OCR token MUST carry:
   `{text, bbox, baseline_dy, strike, conf, source, script}`
   Never store OCR output as a plain string.
6. **Contradiction handling:** Contradiction from NLI is NEVER averaged with entailment.
   3 true claims + 1 contradicted claim != 75% of marks.
   It is: `marks_from_true - contradiction_penalty`.
7. **Verbatim evidence gate:** Every awarded mark MUST have a verbatim evidence quote that fuzzy-matches OCR text with `rapidfuzz.fuzz.ratio >= 90`. If quote fails match — REJECT the mark.
8. **LLM determinism & validation:** `temperature=0`, `seed=42`, JSON-schema output, pydantic validation with max 2 retries. Never allow markdown-wrapped JSON.
9. **Script-first rule:** Do NOT build FastAPI / Celery / React until `evaluate(image_path) -> dict` works as a plain Python script.
10. **No invented rubrics:** Do NOT invent rubric data. If rubrics for real SE questions are not present in `data/rubrics/`, STOP and ask the human. Hallucinated rubrics invalidate the entire project.
11. **Diagrams:** NEVER attempt to grade. If rubric has `diagram_required: true`, detect figure region, mark `diagram_present = true/false`, and add FLAG for manual review. Do not deduct marks for missing diagrams — flag instead.
12. **Comparison tables:** Detect table structure via horizontal + vertical projection profiles, extract per-cell text, grade per property-pair. Do NOT flatten table to prose.
13. **SE glossary override:** `SDLC`, `UML`, `COCOMO`, `DFD`, `SRS`, `CMM`, `CMMI`, `LOC`, `FP`, `CC`, `CI/CD`, `TDD`, `BDD`, `QA`, `SQA` must not be "corrected" by any OCR language model.
14. **Numerical SE routing:** Numerical SE questions (`COCOMO`, `function point`, `cyclomatic complexity`) go to the `sympy` verifier, NOT to NLI. Formula params come from rubric, not LLM.

## "DO NOT" Anti-Patterns
- Do NOT upgrade `paddleocr` above `2.7.3`
- Do NOT send Devanagari to TrOCR
- Do NOT grade diagrams — flag only
- Do NOT average contradiction with entailment
- Do NOT award marks without evidence quote
- Do NOT invent rubric JSON for real questions
- Do NOT build FastAPI/React before `evaluate()` works
- Do NOT tune models after seeing held-out results
- Do NOT report metrics you didn't measure
- Do NOT skip the gate stops

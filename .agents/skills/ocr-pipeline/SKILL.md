---
name: ocr-pipeline
description: Preprocessing, layout segmentation, script routing, and PaddleOCR 2.7.3 + TrOCR cascade transcription.
---

# OCR Pipeline Skill
- Use `PaddleOCR(use_gpu=False)` (`paddleocr==2.7.3`, CPU `paddlepaddle==2.6.1`).
- Resize TrOCR inputs to height ~100px, width <= 600px.
- Never send Devanagari to TrOCR (`if script == "devanagari": assert recognizer != "trocr"`).
- Preserve SE glossary acronyms (`SDLC`, `UML`, `COCOMO`, `DFD`, `SRS`, `CMM`, `CMMI`, `LOC`, `FP`, `CC`, `CI/CD`, `TDD`, `BDD`, `QA`, `SQA`).
- Output token dicts with `{text, bbox, baseline_dy, strike, conf, source, script}`.

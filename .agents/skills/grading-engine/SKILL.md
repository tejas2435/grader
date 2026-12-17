---
name: grading-engine
description: Claim extraction, mDeBERTa NLI verification, contradiction penalty, and verbatim evidence gate.
---

# Grading Engine Skill
- LLM calls: `temperature=0`, `seed=42`, JSON schema output, pydantic validation (max 2 retries), no markdown wrapping.
- NLI: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` on 200-word chunks.
- Never average contradiction with entailment (`marks_from_true - contradiction_penalty`).
- Evidence gate: `rapidfuzz.fuzz.ratio(quote, ocr_text) >= 90` or reject mark.

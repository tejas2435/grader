---
name: stem-verifier
description: SymPy verification for COCOMO, Function Point, Cyclomatic Complexity, and Error Carried Forward (ECF).
---

# STEM Verifier Skill
- Route numerical SE questions (`cocomo`, `function_point`, `cyclomatic_complexity`) to `sympy` verifier, not NLI.
- Formula parameters come from rubric (`NumericalConfig`), not LLM.
- Apply ECF symbolic substitution on arithmetic slips and OCR-disagreement fairness rule.

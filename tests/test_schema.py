"""Schema validation tests for the 5 sample SE rubrics."""

import json
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.schema import SERubric  # noqa: E402
from src.se_glossary import SE_PROTECTED_ACRONYMS, SE_TERMS  # noqa: E402

RUBRIC_IDS = ["SE_Q1", "SE_Q3", "SE_Q4", "SE_Q9", "SE_Q14"]


class TestSERubricSchema(unittest.TestCase):
    """Validate all 5 sample SE rubrics and schema constraints."""

    def test_five_sample_rubrics_validate(self) -> None:
        rubrics_dir = ROOT / "data" / "rubrics"
        for qid in RUBRIC_IDS:
            path = rubrics_dir / f"{qid}.json"
            self.assertTrue(path.exists(), f"Missing rubric file: {path}")
            raw = json.loads(path.read_text(encoding="utf-8"))
            rubric = SERubric.model_validate(raw)
            self.assertEqual(rubric.question_id, qid)

    def test_marks_budget_validator_rejects_overflow(self) -> None:
        raw = json.loads((ROOT / "data" / "rubrics" / "SE_Q1.json").read_text(encoding="utf-8"))
        raw["criteria"][0]["marks"] = 5
        with self.assertRaises(ValidationError):
            SERubric.model_validate(raw)

    def test_glossary_has_at_least_40_terms_and_protected_acronyms(self) -> None:
        self.assertGreaterEqual(len(SE_TERMS), 40)
        for acronym in ["SDLC", "UML", "COCOMO", "DFD", "SRS", "CMM", "CMMI", "LOC", "FP", "CC", "CI/CD", "TDD", "BDD", "QA", "SQA"]:
            self.assertIn(acronym, SE_PROTECTED_ACRONYMS)


if __name__ == "__main__":
    unittest.main()

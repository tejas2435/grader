"""Pydantic v2 schema definitions for Software Engineering grading rubrics."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class QuestionType(str, Enum):
    """Supported Software Engineering question categories."""

    DEFINITION = "definition"
    DESCRIPTIVE = "descriptive"
    COMPARISON = "comparison"
    NUMERICAL = "numerical"
    DIAGRAM_HEAVY = "diagram_heavy"


class Criterion(BaseModel):
    """Individual grading criterion within a rubric."""

    id: str
    desc: str
    marks: float = Field(gt=0)
    type: Literal["concept", "procedure", "final_answer", "justification"]
    steps: Optional[list[str]] = None


class Penalty(BaseModel):
    """Deduction rule for contradictions or specific errors."""

    id: str
    desc: str
    marks: float = Field(lt=0)


class Anchors(BaseModel):
    """Calibration anchor answers for 0, mid, and full marks."""

    model_config = ConfigDict(populate_by_name=True)

    zero: str = Field(alias="0")
    mid: str
    full: str


class ComparisonPair(BaseModel):
    """Expected left/right property comparison row for comparison questions."""

    criterion: str
    left_expected: str
    right_expected: str
    marks: float


class NumericalConfig(BaseModel):
    """Configuration for deterministic SymPy numerical verification."""

    formula: Literal["cocomo", "function_point", "cyclomatic_complexity"]
    formula_params: dict


class DiagramCriterion(BaseModel):
    """Manual-review-only criterion for diagram-required questions."""

    id: str
    desc: str
    marks: float
    grading: Literal["MANUAL_FLAG"] = "MANUAL_FLAG"


class SERubric(BaseModel):
    """Complete Software Engineering question rubric specification."""

    question_id: str
    subject: str = "software_engineering"
    topic: str
    max_marks: float = Field(gt=0)
    command_word: Literal[
        "define",
        "explain",
        "compare",
        "differentiate",
        "calculate",
        "list",
        "justify",
        "draw",
    ]
    question_type: QuestionType
    model_answer: str
    criteria: list[Criterion]
    penalties: list[Penalty] = Field(default_factory=list)
    diagram_required: bool = False
    diagram_marks: float = 0
    diagram_criterion: Optional[DiagramCriterion] = None
    comparison: bool = False
    expected_pairs: Optional[list[ComparisonPair]] = None
    numerical: bool = False
    numerical_config: Optional[NumericalConfig] = None
    allowed_shortcuts: list[str] = Field(default_factory=list)
    ecf: bool = True
    evidence_required: bool = True
    anchors: Anchors

    @model_validator(mode="after")
    def validate_marks_budget(self) -> "SERubric":
        """Ensure criteria + diagram marks do not exceed question max_marks."""
        total = sum(c.marks for c in self.criteria) + self.diagram_marks
        if total > self.max_marks:
            raise ValueError(
                f"Sum of criteria marks ({sum(c.marks for c in self.criteria)}) + "
                f"diagram_marks ({self.diagram_marks}) = {total} exceeds max_marks ({self.max_marks})"
            )
        return self

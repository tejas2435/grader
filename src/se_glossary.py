"""Software Engineering domain glossary and protected acronyms.

Per Locked Rule 13, SE acronyms must never be 'corrected' by an OCR
language model or spell-checker.
"""

SE_PROTECTED_ACRONYMS: list[str] = [
    "SDLC",
    "UML",
    "COCOMO",
    "DFD",
    "SRS",
    "CMM",
    "CMMI",
    "LOC",
    "FP",
    "CC",
    "CI/CD",
    "TDD",
    "BDD",
    "QA",
    "SQA",
    "ERD",
    "SDD",
    "PERT",
    "CPM",
]

SE_TERMS: list[str] = [
    "SDLC",
    "waterfall",
    "agile",
    "scrum",
    "spiral",
    "V-model",
    "prototyping",
    "incremental",
    "iterative",
    "cohesion",
    "coupling",
    "modularity",
    "abstraction",
    "encapsulation",
    "polymorphism",
    "inheritance",
    "refactoring",
    "UML",
    "class diagram",
    "use case diagram",
    "sequence diagram",
    "activity diagram",
    "state diagram",
    "SRS",
    "functional requirement",
    "non-functional requirement",
    "feasibility study",
    "elicitation",
    "traceability",
    "unit testing",
    "integration testing",
    "system testing",
    "acceptance testing",
    "regression testing",
    "black box",
    "white box",
    "boundary value",
    "equivalence partitioning",
    "COCOMO",
    "function point",
    "cyclomatic complexity",
    "LOC",
    "Halstead",
    "CMM",
    "CMMI",
    "configuration management",
    "Gantt chart",
    "PERT",
    "CPM",
    "DevOps",
    "CI/CD",
    "DFD",
    "ERD",
    "SDD",
    "SQA",
    "FP",
    "CC",
    "TDD",
    "BDD",
    "QA",
]

PROTECTED_TERMS_UPPER: set[str] = {term.upper() for term in SE_PROTECTED_ACRONYMS}


def is_protected_acronym(token: str) -> bool:
    """Return True if token matches a protected SE acronym (case-insensitive)."""
    cleaned = token.strip(".,;:()[]{}")
    return cleaned.upper() in PROTECTED_TERMS_UPPER

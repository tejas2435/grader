"""Environment verification script for the SE answer-sheet grader."""

import sys

MODULES = [
    "cv2",
    "numpy",
    "paddleocr",
    "transformers",
    "torch",
    "sympy",
    "pint",
    "rapidfuzz",
    "pydantic",
    "jiwer",
]


def main() -> int:
    print(f"Python: {sys.version}")
    for mod in MODULES:
        __import__(mod)
    print("ALL IMPORTS OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

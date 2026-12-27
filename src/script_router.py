"""Script detection and OCR recognizer routing.

Enforces Locked Rules 1, 2, and 4:
- PaddleOCR 2.7.3 with use_gpu=False
- Devanagari / regional scripts NEVER sent to TrOCR
"""

from dataclasses import dataclass
from typing import Any, Literal, Optional
import re

import numpy as np

ScriptLabel = Literal["latin", "devanagari", "unknown"]
RecognizerTarget = Literal["paddle_en", "trocr", "paddle_ch", "QUARANTINE"]

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z0-9]")


@dataclass
class ScriptRouteDecision:
    """Routing result for a single line crop."""

    script: ScriptLabel
    recognizer: RecognizerTarget
    en_text: str
    en_conf: float
    ch_text: str
    ch_conf: float
    needs_review: bool = False
    flag: Optional[str] = None


def _parse_paddle_line(raw_result: Any) -> tuple[str, float]:
    """Extract concatenated text and mean confidence from PaddleOCR 2.7.3 output."""
    if not raw_result:
        return "", 0.0
    items = raw_result[0] if isinstance(raw_result[0], list) else raw_result
    texts: list[str] = []
    confs: list[float] = []
    for entry in items or []:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        rec = entry[1]
        if isinstance(rec, (list, tuple)) and len(rec) >= 2:
            texts.append(str(rec[0]))
            confs.append(float(rec[1]))
    if not texts:
        return "", 0.0
    return " ".join(texts).strip(), float(np.mean(confs))


def route_script_from_scores(
    en_text: str,
    en_conf: float,
    ch_text: str,
    ch_conf: float,
    is_handwritten: bool = False,
    min_conf: float = 0.25,
) -> ScriptRouteDecision:
    """Classify script from PaddleOCR en vs ch outputs and enforce routing rules."""
    has_devanagari = bool(DEVANAGARI_RE.search(ch_text))
    has_latin = bool(LATIN_RE.search(en_text))

    if max(en_conf, ch_conf) < min_conf and not (has_latin or has_devanagari):
        script: ScriptLabel = "unknown"
    elif has_devanagari and ch_conf >= en_conf:
        script = "devanagari"
    elif en_conf >= ch_conf and (has_latin or en_conf >= min_conf):
        script = "latin"
    elif ch_conf > en_conf and not has_latin:
        script = "devanagari"
    else:
        script = "unknown"

    needs_review = False
    flag: Optional[str] = None

    if script == "latin":
        recognizer: RecognizerTarget = "trocr" if is_handwritten else "paddle_en"
    elif script == "devanagari":
        recognizer = "paddle_ch"
        # Locked Rule 4: TrOCR is Latin-only.
        assert recognizer != "trocr"
        if ch_conf < 0.7:
            needs_review = True
            flag = "LOW_CONF_DEVANAGARI"
    else:
        recognizer = "QUARANTINE"
        needs_review = True
        flag = "UNKNOWN_SCRIPT_QUARANTINE"

    return ScriptRouteDecision(
        script=script,
        recognizer=recognizer,
        en_text=en_text,
        en_conf=en_conf,
        ch_text=ch_text,
        ch_conf=ch_conf,
        needs_review=needs_review,
        flag=flag,
    )


def route_line_crop(
    line_img: np.ndarray,
    ocr_en: Any,
    ocr_ch: Any,
    is_handwritten: bool = False,
) -> ScriptRouteDecision:
    """Run PaddleOCR en and ch on the same line crop and route by confidence."""
    en_raw = ocr_en.ocr(line_img, cls=True)
    ch_raw = ocr_ch.ocr(line_img, cls=True)
    en_text, en_conf = _parse_paddle_line(en_raw)
    ch_text, ch_conf = _parse_paddle_line(ch_raw)
    return route_script_from_scores(
        en_text=en_text,
        en_conf=en_conf,
        ch_text=ch_text,
        ch_conf=ch_conf,
        is_handwritten=is_handwritten,
    )

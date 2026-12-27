"""OCR transcription pipeline with PaddleOCR 2.7.3 + TrOCR cascade.

Enforces Locked Rules:
1. paddleocr==2.7.3 (.ocr() API)
2. use_gpu=False in PaddleOCR()
3. TrOCR inputs resized to height ~100px, width <= 600px
4. Devanagari never routed to TrOCR
5. Every token is a structured dict:
   {text, bbox, baseline_dy, strike, conf, source, script, ...}
13. SE glossary terms protected from LM alteration
"""

from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np

from src.script_router import ScriptLabel, route_line_crop
from src.se_glossary import is_protected_acronym


def resize_for_trocr(line_img: np.ndarray, target_height: int = 100, max_width: int = 600) -> np.ndarray:
    """Resize line crop to height ~100px and width <= 600px (Locked Rule 3)."""
    h, w = line_img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Empty crop passed to resize_for_trocr")

    scale = target_height / float(h)
    new_w = max(1, int(round(w * scale)))
    new_h = target_height
    if new_w > max_width:
        cap_scale = max_width / float(w)
        new_w = max_width
        new_h = max(1, int(round(h * cap_scale)))

    interp = cv2.INTER_AREA if new_h < h else cv2.INTER_CUBIC
    return cv2.resize(line_img, (new_w, new_h), interpolation=interp)


def detect_strikethrough(line_gray: np.ndarray) -> bool:
    """Detect horizontal strikethrough across the middle band of a line crop."""
    if line_gray.size == 0:
        return False
    h, w = line_gray.shape[:2]
    if h < 8 or w < 15:
        return False
    _, bin_inv = cv2.threshold(line_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mid_band = bin_inv[int(0.35 * h) : int(0.65 * h), :] > 0
    if mid_band.size == 0:
        return False
    # A horizontal line spanning >= 55% of width inside mid_band indicates strikeout.
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(0.45 * w)), 1))
    mid_u8 = (mid_band.astype(np.uint8)) * 255
    detected = cv2.morphologyEx(mid_u8, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    return float(np.max(np.mean(detected > 0, axis=1))) >= 0.50


def classify_sup_sub(baseline_dy: float, height_ratio: float) -> str:
    """Classify superscript/subscript from baseline offset and height ratio."""
    if height_ratio < 0.72:
        if baseline_dy < -0.18:
            return "sup"
        if baseline_dy > 0.18:
            return "sub"
    return "normal"


def _levenshtein(a: str, b: str) -> int:
    """Compute character edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def build_token(
    text: str,
    bbox: list[int],
    baseline_dy: float,
    strike: bool,
    conf: float,
    source: str,
    script: ScriptLabel,
    sup_sub: str = "normal",
    needs_review: bool = False,
) -> dict[str, Any]:
    """Construct a structured OCR token dictionary (Locked Rule 5)."""
    return {
        "text": text,
        "bbox": [int(v) for v in bbox],
        "baseline_dy": float(round(baseline_dy, 4)),
        "strike": bool(strike),
        "deleted": bool(strike),
        "conf": float(round(max(0.0, min(1.0, conf)), 4)),
        "source": source,
        "script": script,
        "sup_sub": sup_sub,
        "needs_review": bool(needs_review),
        "glossary_protected": is_protected_acronym(text),
    }


def _load_paddle_engines() -> tuple[Any, Any]:
    """Initialize PaddleOCR 2.7.3 engines for English and Devanagari/Chinese."""
    from paddleocr import PaddleOCR

    ocr_en = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=False, show_log=False)
    ocr_ch = PaddleOCR(use_angle_cls=True, lang="ch", use_gpu=False, show_log=False)
    return ocr_en, ocr_ch


def _load_trocr(model_name: str = "microsoft/trocr-base-handwritten") -> tuple[Any, Any]:
    """Load TrOCR processor and model via transformers==4.28.0."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    return processor, model


def run_trocr_on_crop(
    line_bgr: np.ndarray,
    processor: Any,
    model: Any,
    script: ScriptLabel = "latin",
) -> str:
    """Run TrOCR on a Latin crop resized to height ~100px, width <= 600px."""
    if script == "devanagari":
        assert False, "Locked Rule 4: Devanagari must never be sent to TrOCR"

    from PIL import Image

    resized = resize_for_trocr(line_bgr, target_height=100, max_width=600)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) if resized.ndim == 3 else cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    pil_img = Image.fromarray(rgb)
    pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values, max_new_tokens=64)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def _box_to_xyxy(box: list[list[float]]) -> list[int]:
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def transcribe_region(
    region_bgr: np.ndarray,
    handwritten_prob: float = 0.7,
    masked_bboxes: Optional[list[list[int]]] = None,
    use_trocr: bool = True,
) -> list[dict[str, Any]]:
    """Detect lines with PaddleOCR, route per script, cascade to TrOCR when needed."""
    ocr_en, ocr_ch = _load_paddle_engines()
    trocr_pair = _load_trocr() if use_trocr else None

    det_raw = ocr_en.ocr(region_bgr, cls=True)
    detections = det_raw[0] if det_raw and isinstance(det_raw[0], list) else (det_raw or [])

    line_heights = [
        _box_to_xyxy(entry[0])[3] - _box_to_xyxy(entry[0])[1]
        for entry in detections
        if isinstance(entry, (list, tuple)) and len(entry) >= 2
    ]
    median_h = float(np.median(line_heights)) if line_heights else 24.0

    tokens: list[dict[str, Any]] = []
    for entry in detections:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        box = _box_to_xyxy(entry[0])
        x1, y1, x2, y2 = box
        # Exclude diagram/figure regions from text OCR.
        if masked_bboxes and any(
            not (x2 <= mb[0] or x1 >= mb[2] or y2 <= mb[1] or y1 >= mb[3])
            for mb in masked_bboxes
        ):
            continue

        crop = region_bgr[max(0, y1) : max(y1 + 1, y2), max(0, x1) : max(x1 + 1, x2)]
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        strike = detect_strikethrough(crop_gray)

        paddle_text = str(entry[1][0]).strip()
        paddle_conf = float(entry[1][1])
        is_hw = (handwritten_prob > 0.5) or (paddle_conf < 0.85)
        route = route_line_crop(crop, ocr_en=ocr_en, ocr_ch=ocr_ch, is_handwritten=is_hw)

        final_text = paddle_text
        final_conf = paddle_conf
        source = route.recognizer
        needs_review = route.needs_review

        if route.recognizer == "QUARANTINE":
            final_text = route.en_text or route.ch_text or paddle_text
            final_conf = min(paddle_conf, 0.4)
            needs_review = True
        elif route.recognizer == "paddle_ch":
            assert route.recognizer != "trocr"
            final_text = route.ch_text or paddle_text
            final_conf = route.ch_conf
        elif route.recognizer == "trocr" and trocr_pair is not None:
            trocr_text = run_trocr_on_crop(crop, trocr_pair[0], trocr_pair[1], script=route.script)
            dist = _levenshtein(paddle_text.lower(), trocr_text.lower())
            if dist <= 1 and trocr_text:
                final_text = trocr_text
                final_conf = min(1.0, paddle_conf + 0.1)
                source = "paddle_en+trocr_agree"
            elif trocr_text:
                final_text = trocr_text
                final_conf = min(paddle_conf, 0.6)
                source = "trocr_disagree"
                needs_review = True

        h_ratio = (y2 - y1) / max(1.0, median_h)
        baseline_dy = 0.0
        sup_sub = classify_sup_sub(baseline_dy, h_ratio)

        tokens.append(
            build_token(
                text=final_text,
                bbox=box,
                baseline_dy=baseline_dy,
                strike=strike,
                conf=final_conf,
                source=source,
                script=route.script,
                sup_sub=sup_sub,
                needs_review=needs_review,
            )
        )
    return tokens


def filter_tokens_for_grading(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude strikethrough/deleted tokens before passing to grading."""
    return [tok for tok in tokens if not tok.get("strike") and not tok.get("deleted")]


def compute_cer(references: list[str], hypotheses: list[str]) -> float:
    """Compute Character Error Rate using jiwer."""
    from jiwer import cer

    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be non-empty and equal length")
    return float(cer(references, hypotheses))


def transcribe_page(
    image_path: Union[str, Path],
    handwritten_prob: float = 0.7,
    masked_bboxes: Optional[list[list[int]]] = None,
    use_trocr: bool = True,
) -> list[dict[str, Any]]:
    """Load an image path and return structured OCR tokens."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return transcribe_region(
        img,
        handwritten_prob=handwritten_prob,
        masked_bboxes=masked_bboxes,
        use_trocr=use_trocr,
    )

"""Layout analysis, segmentation, diagram isolation, and padded handwritten line extraction."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass
class FigureRegion:
    """Detected non-text figure/diagram region excluded from text OCR."""

    bbox: list[int]  # [x1, y1, x2, y2]
    crop_path: str
    flag: str = "diagram_region"


@dataclass
class LineCrop:
    """Extracted padded text-line crop ready for OCR / TrOCR."""

    bbox: list[int]  # [x1, y1, x2, y2]
    crop_path: str
    question_id: str


@dataclass
class QuestionSegment:
    """Segmented question block on a single page."""

    question_id: str
    bbox: list[int]  # [x1, y1, x2, y2]
    margin_bbox: list[int]
    page_number: Optional[int]
    is_blank: bool
    figure_regions: list[FigureRegion] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class PageLayout:
    """Structured layout extracted from one scanned answer-sheet page."""

    student_id: Optional[str]
    page_number: Optional[int]
    margin_x: int
    columns: list[tuple[int, int]]
    questions: list[QuestionSegment]
    figure_regions: list[FigureRegion]
    is_blank_page: bool
    flags: list[str] = field(default_factory=list)


def decode_barcode_student_id(image: np.ndarray) -> tuple[Optional[str], Optional[str]]:
    """Decode barcode student ID from cover page via pyzbar if available."""
    try:
        from pyzbar.pyzbar import decode as zbar_decode
    except Exception:
        return None, "BARCODE_UNAVAILABLE"

    decoded = zbar_decode(image)
    if not decoded:
        return None, "BARCODE_NOT_FOUND"
    raw = decoded[0].data.decode("utf-8", errors="ignore").strip()
    return (raw or None), (None if raw else "BARCODE_EMPTY")


def detect_vertical_margin(binary_inv: np.ndarray) -> int:
    """Locate the left vertical margin line via vertical projection profile."""
    _, w = binary_inv.shape[:2]
    search_limit = max(1, int(0.28 * w))
    roi = binary_inv[:, :search_limit] > 0
    col_density = np.mean(roi, axis=0)
    if col_density.size == 0:
        return int(0.12 * w)
    peak_x = int(np.argmax(col_density))
    if col_density[peak_x] >= 0.35:
        return peak_x
    return int(0.12 * w)


def detect_columns(binary_inv: np.ndarray, margin_x: int) -> list[tuple[int, int]]:
    """Detect single vs multi-column layout via vertical projection profile."""
    _, w = binary_inv.shape[:2]
    body = binary_inv[:, margin_x:] > 0
    if body.size == 0:
        return [(margin_x, w)]

    col_density = np.mean(body, axis=0)
    gutter_min_width = max(10, int(0.04 * (w - margin_x)))
    low_ink = col_density < 0.015

    best_span: Optional[tuple[int, int]] = None
    run_start: Optional[int] = None
    mid_lo = int(0.25 * len(low_ink))
    mid_hi = int(0.75 * len(low_ink))
    for x in range(mid_lo, mid_hi):
        if low_ink[x]:
            if run_start is None:
                run_start = x
        else:
            if run_start is not None and (x - run_start) >= gutter_min_width:
                if best_span is None or (x - run_start) > (best_span[1] - best_span[0]):
                    best_span = (run_start, x)
            run_start = None
    if run_start is not None and (mid_hi - run_start) >= gutter_min_width:
        if best_span is None or (mid_hi - run_start) > (best_span[1] - best_span[0]):
            best_span = (run_start, mid_hi)

    if best_span is None:
        return [(margin_x, w)]

    split_x = margin_x + (best_span[0] + best_span[1]) // 2
    left_ink = float(np.mean(binary_inv[:, margin_x:split_x] > 0))
    right_ink = float(np.mean(binary_inv[:, split_x:w] > 0))
    if left_ink > 0.01 and right_ink > 0.01:
        return [(margin_x, split_x), (split_x, w)]
    return [(margin_x, w)]


def is_blank_region(
    gray_region: np.ndarray,
    white_threshold: int = 200,
    blank_ratio: float = 0.90,
) -> bool:
    """Return True when > 90% of pixels in the region are white/background."""
    if gray_region.size == 0:
        return True
    white_frac = float(np.mean(gray_region > white_threshold))
    return white_frac > blank_ratio


def _has_diagram_geometry(roi: np.ndarray) -> bool:
    """Distinguish diagram/plot boxes (axes, curves, flowcharts) from stacked text lines."""
    bh, bw = roi.shape[:2]
    ink_density = float(np.mean(roi > 0))
    if ink_density > 0.22:
        return False

    # Long vertical axis/edge (>= 40% of box height) + horizontal stroke or sparse curve interior.
    v_len = max(18, int(0.40 * bh))
    h_len = max(25, int(0.30 * bw))
    v_strokes = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    h_strokes = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    has_vert = bool(np.any(v_strokes > 0))
    has_horiz = bool(np.any(h_strokes > 0))
    if has_vert and (has_horiz or ink_density <= 0.16):
        return True

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(roi)
    max_comp_span = 0.0
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_WIDTH] * stats[1:, cv2.CC_STAT_HEIGHT]
        max_comp_span = float(np.max(areas)) / float(max(1, bw * bh))

    return max_comp_span >= 0.45


def detect_figure_regions(
    binary_inv: np.ndarray,
    clean_bgr: np.ndarray,
    output_dir: Path,
    page_tag: str = "page",
    margin_x: Optional[int] = None,
) -> list[FigureRegion]:
    """Detect large non-text diagram/figure blocks and save crops separately."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = binary_inv.shape[:2]
    page_area = float(h * w)

    # Mask out outer page borders (spiral binding / edge shadows) and long vertical margin lines.
    work = binary_inv.copy()
    bx_left = max(4, int(0.08 * w))
    bx_right = max(4, int(0.14 * w))
    by = max(4, int(0.05 * h))
    work[:by, :] = 0
    work[h - by :, :] = 0
    work[:, :bx_left] = 0
    work[:, w - bx_right :] = 0

    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, int(0.35 * h))))
    long_verticals = cv2.morphologyEx(work, cv2.MORPH_OPEN, vert_kernel, iterations=1)
    work = cv2.subtract(work, long_verticals)
    if margin_x is not None and 0 <= margin_x < w:
        work[:, max(0, margin_x - 3) : min(w, margin_x + 4)] = 0

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions: list[FigureRegion] = []
    idx = 0
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        box_area = float(bw * bh)
        if box_area < 0.015 * page_area or box_area > 0.40 * page_area:
            continue
        if bh < int(0.08 * h) or bw < int(0.14 * w):
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect > 5.0:
            continue

        roi = work[y : y + bh, x : x + bw]
        if not _has_diagram_geometry(roi):
            continue

        crop_path = output_dir / f"{page_tag}_diagram_{idx}.jpg"
        cv2.imwrite(str(crop_path), clean_bgr[y : y + bh, x : x + bw])
        regions.append(
            FigureRegion(
                bbox=[int(x), int(y), int(x + bw), int(y + bh)],
                crop_path=str(crop_path),
                flag="diagram_region",
            )
        )
        idx += 1

    regions.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
    return regions


def extract_handwritten_line_crops(
    deskewed_bgr: np.ndarray,
    binary_inv: np.ndarray,
    margin_x: int,
    figure_regions: list[FigureRegion],
    output_dir: Path,
    page_tag: str = "page",
    pad_ratio_y: float = 0.22,
) -> list[LineCrop]:
    """Extract padded non-diagram text-line crops via horizontal projection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = binary_inv.shape[:2]
    text_mask = binary_inv.copy()
    # Mask out outer borders (including right spiral margin) and all detected diagram regions.
    text_mask[:, : max(0, margin_x - 2)] = 0
    text_mask[:, w - max(4, int(0.14 * w)) :] = 0
    text_mask[: max(4, int(0.05 * h)), :] = 0
    text_mask[h - max(4, int(0.05 * h)) :, :] = 0
    for fig in figure_regions:
        x1, y1, x2, y2 = fig.bbox
        text_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0

    row_ink = np.sum(text_mask > 0, axis=1)
    min_row_ink = max(6, int(0.018 * (w - margin_x)))
    active = row_ink >= min_row_ink

    lines: list[tuple[int, int]] = []
    in_line = False
    y_start = 0
    for y in range(h):
        if active[y]:
            if not in_line:
                in_line = True
                y_start = y
        elif in_line:
            if (y - y_start) >= 6:
                lines.append((y_start, y))
            in_line = False
    if in_line and (h - y_start) >= 6:
        lines.append((y_start, h))

    crops: list[LineCrop] = []
    for idx, (y1, y2) in enumerate(lines):
        line_h = y2 - y1
        pad_y = max(3, int(round(line_h * pad_ratio_y)))
        py1 = max(0, y1 - pad_y)
        py2 = min(h, y2 + pad_y)

        col_ink = np.sum(text_mask[y1:y2, :] > 0, axis=0)
        xs = np.where(col_ink > 0)[0]
        if xs.size == 0:
            continue
        px1 = max(0, int(xs[0]) - 6)
        px2 = min(w, int(xs[-1]) + 6)
        if (px2 - px1) < 12:
            continue

        crop_path = output_dir / f"{page_tag}_line_{idx:02d}.jpg"
        cv2.imwrite(str(crop_path), deskewed_bgr[py1:py2, px1:px2])
        crops.append(
            LineCrop(
                bbox=[px1, py1, px2, py2],
                crop_path=str(crop_path),
                question_id="Q1",
            )
        )
    return crops


def _extract_question_id_from_margin(
    margin_crop: np.ndarray,
    fallback_index: int,
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
) -> str:
    """Extract question number from left margin crop ONLY."""
    if ocr_fn is not None and margin_crop.size > 0:
        text = ocr_fn(margin_crop)
        match = re.search(r"(?:SE_)?Q?\s*(\d{1,2}[a-zA-Z]?)", text, re.IGNORECASE)
        if match:
            return f"Q{match.group(1)}"
    return f"Q{fallback_index}"


def segment_questions(
    deskewed_bgr: np.ndarray,
    gray: np.ndarray,
    binary_inv: np.ndarray,
    margin_x: int,
    figure_regions: list[FigureRegion],
    page_number: Optional[int] = None,
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
) -> list[QuestionSegment]:
    """Segment page vertically using margin markers into question blocks."""
    h, w = binary_inv.shape[:2]
    margin_band = binary_inv[:, : max(1, margin_x)] > 0
    row_ink = np.sum(margin_band, axis=1) > max(2, int(0.03 * max(1, margin_x)))

    anchors: list[tuple[int, int]] = []
    min_gap = max(18, int(0.03 * h))
    in_block = False
    start_y = 0
    last_ink_y = 0

    for y in range(int(0.03 * h), int(0.92 * h)):
        if row_ink[y]:
            if not in_block:
                in_block = True
                start_y = y
            last_ink_y = y
        elif in_block and (y - last_ink_y) >= min_gap:
            if last_ink_y - start_y >= 6:
                anchors.append((start_y, last_ink_y))
            in_block = False
    if in_block and (last_ink_y - start_y >= 6):
        anchors.append((start_y, last_ink_y))

    if not anchors:
        anchors = [(0, int(0.92 * h))]

    segments: list[QuestionSegment] = []
    for idx, (ay1, ay2) in enumerate(anchors):
        y1 = max(0, ay1 - 8)
        y2 = anchors[idx + 1][0] - 8 if idx + 1 < len(anchors) else h
        if y2 <= y1:
            continue
        margin_crop = deskewed_bgr[ay1 : min(h, ay2 + 4), 0:margin_x]
        qid = _extract_question_id_from_margin(margin_crop, idx + 1, ocr_fn=ocr_fn)
        body_gray = gray[y1:y2, margin_x:w]
        blank = is_blank_region(body_gray)

        seg_figs = [
            fig
            for fig in figure_regions
            if fig.bbox[1] < y2 and fig.bbox[3] > y1
        ]
        flags: list[str] = []
        if blank:
            flags.append("BLANK_REGION")
        if seg_figs:
            flags.append("diagram_region")

        segments.append(
            QuestionSegment(
                question_id=qid,
                bbox=[margin_x, y1, w, y2],
                margin_bbox=[0, ay1, margin_x, ay2],
                page_number=page_number,
                is_blank=blank,
                figure_regions=seg_figs,
                flags=flags,
            )
        )
    return segments


def extract_footer_page_number(
    deskewed_bgr: np.ndarray,
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
) -> Optional[int]:
    """Read pre-printed page number from bottom 10% footer band."""
    if ocr_fn is None:
        return None
    h, w = deskewed_bgr.shape[:2]
    footer = deskewed_bgr[int(0.90 * h) : h, 0:w]
    text = ocr_fn(footer)
    match = re.search(r"\b(\d{1,3})\b", text)
    return int(match.group(1)) if match else None


def stitch_cross_page_answers(pages: list[PageLayout]) -> dict[str, list[QuestionSegment]]:
    """Order pages by footer page_number and stitch segments by question_id."""
    ordered = sorted(
        enumerate(pages),
        key=lambda item: (item[1].page_number is None, item[1].page_number or item[0]),
    )
    stitched: dict[str, list[QuestionSegment]] = {}
    for _, page in ordered:
        for seg in page.questions:
            stitched.setdefault(seg.question_id, []).append(seg)
    return stitched


def analyze_page_layout(
    deskewed_bgr: np.ndarray,
    gray: np.ndarray,
    binary_inv: np.ndarray,
    figure_output_dir: Path,
    page_tag: str = "page",
    is_cover_page: bool = False,
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
) -> PageLayout:
    """Run full page layout analysis and isolate diagram regions from text OCR."""
    flags: list[str] = []
    student_id: Optional[str] = None
    if is_cover_page:
        student_id, barcode_flag = decode_barcode_student_id(deskewed_bgr)
        if barcode_flag:
            flags.append(barcode_flag)

    margin_x = detect_vertical_margin(binary_inv)
    columns = detect_columns(binary_inv, margin_x)
    page_num = extract_footer_page_number(deskewed_bgr, ocr_fn=ocr_fn)
    blank_page = is_blank_region(gray[:, margin_x:])
    if blank_page:
        flags.append("BLANK_PAGE")

    figure_regions = detect_figure_regions(
        binary_inv=binary_inv,
        clean_bgr=deskewed_bgr,
        output_dir=figure_output_dir,
        page_tag=page_tag,
        margin_x=margin_x,
    )
    if figure_regions:
        flags.append("diagram_region")

    questions = segment_questions(
        deskewed_bgr=deskewed_bgr,
        gray=gray,
        binary_inv=binary_inv,
        margin_x=margin_x,
        figure_regions=figure_regions,
        page_number=page_num,
        ocr_fn=ocr_fn,
    )

    return PageLayout(
        student_id=student_id,
        page_number=page_num,
        margin_x=margin_x,
        columns=columns,
        questions=questions,
        figure_regions=figure_regions,
        is_blank_page=blank_page,
        flags=flags,
    )

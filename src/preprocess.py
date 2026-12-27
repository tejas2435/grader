"""Image preprocessing pipeline for scanned handwritten and printed answer sheets.

Includes:
- Multi-color highlighter suppression (yellow/green/pink) keeping pen ink sharp
- Flat-field illumination normalization + CLAHE contrast enhancement
- 1.2x canvas-expanded HoughLines deskewing
- Adaptive binarization + tilt-tolerant stroke-preserving ruled-line removal
- Low-quality blur/contrast flagging
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import cv2
import numpy as np


@dataclass
class PreprocessResult:
    """Output bundle from preprocessing a scanned answer-sheet page."""

    deskewed_bgr: np.ndarray
    gray: np.ndarray
    normalized_gray: np.ndarray
    binary_inv: np.ndarray
    clean_binary: np.ndarray
    skew_angle_deg: float
    laplacian_var: float
    gray_std: float
    contrast_range: float
    low_quality: bool
    flags: list[str] = field(default_factory=list)


def expand_canvas(image: np.ndarray, scale: float = 1.2) -> np.ndarray:
    """Expand image canvas symmetrically by `scale` before affine rotation."""
    h, w = image.shape[:2]
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))
    pad_top = max(0, (new_h - h) // 2)
    pad_bottom = max(0, new_h - h - pad_top)
    pad_left = max(0, (new_w - w) // 2)
    pad_right = max(0, new_w - w - pad_left)
    border_val = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.copyMakeBorder(
        image,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=border_val,
    )


def suppress_highlighter_to_gray(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR to grayscale while suppressing bright highlighter marks.

    Yellow highlighter reflects Red+Green and absorbs Blue, so the Red channel
    keeps blue/black pen ink dark while making yellow highlighter vanish into
    the paper background. Pink/green highlights follow the analogous channels.
    """
    if bgr.ndim != 3:
        return bgr
    b_ch, g_ch, r_ch = cv2.split(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    sat_bright = (s_ch >= 45) & (v_ch >= 120)
    yellow_orange = sat_bright & (h_ch >= 12) & (h_ch <= 45)
    green = sat_bright & (h_ch > 45) & (h_ch <= 85)
    pink_red = sat_bright & ((h_ch >= 135) | (h_ch < 12))

    out = gray.copy()
    out = np.where(yellow_orange, r_ch, out)
    out = np.where(green, g_ch, out)
    out = np.where(pink_red, np.maximum(r_ch, b_ch), out)
    return out


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Correct uneven lighting shadows via morphological background division + CLAHE."""
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
    background = np.maximum(background, 1)
    norm = np.clip((gray.astype(np.float32) / background.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate dominant near-horizontal skew angle (degrees) via HoughLines."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_votes = max(60, gray.shape[1] // 4)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, min_votes)
    if lines is None:
        return 0.0

    angles: list[float] = []
    for line in lines[:, 0, :]:
        theta = float(line[1])
        deg = float(np.degrees(theta) - 90.0)
        if -15.0 <= deg <= 15.0:
            angles.append(deg)

    if not angles:
        return 0.0
    return float(np.median(angles))


def deskew_image(image: np.ndarray, scale: float = 1.2) -> tuple[np.ndarray, float]:
    """Expand canvas by 1.2x, estimate skew via HoughLines, and deskew."""
    gray_orig = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    angle = estimate_skew_angle(gray_orig)
    expanded = expand_canvas(image, scale=scale)
    if abs(angle) < 0.15:
        return expanded, 0.0

    eh, ew = expanded.shape[:2]
    center = (ew / 2.0, eh / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_val = (255, 255, 255) if expanded.ndim == 3 else 255
    rotated = cv2.warpAffine(
        expanded,
        matrix,
        (ew, eh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return rotated, angle


def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    """Return inverted binary image (foreground ink = 255, background = 0)."""
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21,
        C=14,
    )


def remove_ruled_lines(binary_inv: np.ndarray) -> np.ndarray:
    """Remove tilted/wavy notebook ruled lines while preserving crossing handwriting."""
    _, w = binary_inv.shape[:2]
    kernel_len = max(35, w // 7)
    # Slight vertical dilation bridges 1px step jumps from slight line curvature/tilt.
    dilated_v = cv2.dilate(binary_inv, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
    long_runs = cv2.morphologyEx(dilated_v, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    line_band = cv2.dilate(long_runs, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)

    candidate_line_pixels = (binary_inv > 0) & (line_band > 0)
    # Protect crossing handwritten strokes that extend >= 2px above or below the thin line band.
    above = np.roll(binary_inv, 3, axis=0) > 0
    below = np.roll(binary_inv, -3, axis=0) > 0
    crossing_ink = candidate_line_pixels & (above | below)

    cleaned = binary_inv.copy()
    cleaned[candidate_line_pixels & ~crossing_ink] = 0
    # Remove isolated 1-2px speckles left behind by ruled lines.
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    return cleaned


def assess_quality(
    gray: np.ndarray,
    laplacian_threshold: float = 50.0,
    std_threshold: float = 18.0,
    contrast_threshold: float = 40.0,
) -> tuple[float, float, float, bool]:
    """Flag blurry or washed-out scans via Laplacian variance, gray std, and contrast span."""
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gray_std = float(np.std(gray))
    p5, p95 = np.percentile(gray, [5, 95])
    contrast_range = float(p95 - p5)
    low_quality = (
        (lap_var < laplacian_threshold)
        or (gray_std < std_threshold and contrast_range < contrast_threshold)
    )
    return lap_var, gray_std, contrast_range, low_quality


def preprocess_page(
    image_or_path: Union[str, Path, np.ndarray],
    laplacian_threshold: float = 50.0,
    std_threshold: float = 18.0,
) -> PreprocessResult:
    """Run full preprocessing on a scanned handwritten or printed answer-sheet image."""
    if isinstance(image_or_path, (str, Path)):
        img = cv2.imread(str(image_or_path))
        if img is None:
            raise FileNotFoundError(f"Could not load image: {image_or_path}")
    else:
        img = image_or_path.copy()

    deskewed, angle = deskew_image(img, scale=1.2)
    raw_gray = suppress_highlighter_to_gray(deskewed)
    normalized_gray = normalize_illumination(raw_gray)

    lap_var, gray_std, contrast_range, low_quality = assess_quality(
        normalized_gray,
        laplacian_threshold=laplacian_threshold,
        std_threshold=std_threshold,
    )
    binary_inv = adaptive_binarize(normalized_gray)
    binary_no_lines = remove_ruled_lines(binary_inv)
    clean_binary = cv2.bitwise_not(binary_no_lines)

    flags: list[str] = []
    if low_quality:
        flags.append("LOW_QUALITY_SCAN")

    return PreprocessResult(
        deskewed_bgr=deskewed,
        gray=raw_gray,
        normalized_gray=normalized_gray,
        binary_inv=binary_no_lines,
        clean_binary=clean_binary,
        skew_angle_deg=angle,
        laplacian_var=lap_var,
        gray_std=gray_std,
        contrast_range=contrast_range,
        low_quality=low_quality,
        flags=flags,
    )

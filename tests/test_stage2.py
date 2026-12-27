"""Unit and integration tests for Stage 2 (preprocessing, layout, routing, transcription)."""

from pathlib import Path
import shutil
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.layout import (  # noqa: E402
    PageLayout,
    QuestionSegment,
    analyze_page_layout,
    detect_columns,
    extract_handwritten_line_crops,
    is_blank_region,
    stitch_cross_page_answers,
)
from src.preprocess import (  # noqa: E402
    expand_canvas,
    preprocess_page,
    suppress_highlighter_to_gray,
)
from src.script_router import route_script_from_scores  # noqa: E402
from src.transcribe import (  # noqa: E402
    build_token,
    classify_sup_sub,
    detect_strikethrough,
    filter_tokens_for_grading,
    resize_for_trocr,
    run_trocr_on_crop,
)


class TestStage2Pipeline(unittest.TestCase):
    """Verify preprocessing, layout, script routing, and transcription guards."""

    def test_expand_canvas_and_low_quality_flag(self) -> None:
        img = np.full((100, 200, 3), 240, dtype=np.uint8)
        expanded = expand_canvas(img, scale=1.2)
        self.assertEqual(expanded.shape, (120, 240, 3))

        pre = preprocess_page(img)
        self.assertTrue(pre.low_quality)
        self.assertIn("LOW_QUALITY_SCAN", pre.flags)

    def test_preprocess_and_layout_on_sample_01(self) -> None:
        sample = ROOT / "data" / "sheets" / "sample_01.jpg"
        self.assertTrue(sample.exists(), "sample_01.jpg must exist")
        pre = preprocess_page(sample)
        self.assertGreater(pre.laplacian_var, 50.0)
        self.assertFalse(pre.low_quality)

        # Yellow highlight suppression must preserve dark pen ink under highlight.
        img = cv2.imread(str(sample))
        dehl = suppress_highlighter_to_gray(img)
        self.assertEqual(dehl.shape[:2], img.shape[:2])

        diag_dir = ROOT / "outputs" / "_test_diagrams"
        lines_dir = ROOT / "outputs" / "_test_lines"
        try:
            layout = analyze_page_layout(
                pre.deskewed_bgr,
                pre.gray,
                pre.binary_inv,
                diag_dir,
                page_tag="sample_test",
                is_cover_page=True,
            )
            self.assertGreater(len(layout.questions), 0)
            self.assertEqual(len(layout.figure_regions), 1)
            for fig in layout.figure_regions:
                self.assertEqual(fig.flag, "diagram_region")
                self.assertTrue(Path(fig.crop_path).exists())

            lines = extract_handwritten_line_crops(
                pre.deskewed_bgr,
                pre.binary_inv,
                layout.margin_x,
                layout.figure_regions,
                lines_dir,
                page_tag="sample_test",
            )
            self.assertGreaterEqual(len(lines), 10)
            for line in lines:
                self.assertTrue(Path(line.crop_path).exists())
        finally:
            shutil.rmtree(diag_dir, ignore_errors=True)
            shutil.rmtree(lines_dir, ignore_errors=True)

    def test_blank_region_and_two_column_detection(self) -> None:
        blank = np.full((100, 100), 255, dtype=np.uint8)
        self.assertTrue(is_blank_region(blank))

        two_col = np.zeros((200, 400), dtype=np.uint8)
        two_col[20:180, 60:170] = 255
        two_col[20:180, 240:360] = 255
        cols = detect_columns(two_col, margin_x=40)
        self.assertEqual(len(cols), 2)

    def test_cross_page_stitching_orders_by_page_number(self) -> None:
        p2 = PageLayout(
            student_id=None,
            page_number=2,
            margin_x=40,
            columns=[(40, 400)],
            questions=[QuestionSegment("Q3", [40, 0, 400, 200], [0, 0, 40, 50], 2, False)],
            figure_regions=[],
            is_blank_page=False,
        )
        p1 = PageLayout(
            student_id=None,
            page_number=1,
            margin_x=40,
            columns=[(40, 400)],
            questions=[QuestionSegment("Q3", [40, 200, 400, 400], [0, 200, 40, 250], 1, False)],
            figure_regions=[],
            is_blank_page=False,
        )
        stitched = stitch_cross_page_answers([p2, p1])
        self.assertEqual([s.page_number for s in stitched["Q3"]], [1, 2])

    def test_script_router_guards(self) -> None:
        r_lat_pr = route_script_from_scores("Waterfall model", 0.92, "Waterfall", 0.80, is_handwritten=False)
        self.assertEqual((r_lat_pr.script, r_lat_pr.recognizer), ("latin", "paddle_en"))

        r_lat_hw = route_script_from_scores("Waterfall model", 0.72, "Water", 0.50, is_handwritten=True)
        self.assertEqual((r_lat_hw.script, r_lat_hw.recognizer), ("latin", "trocr"))

        r_dev = route_script_from_scores("abc", 0.35, "\u0938\u0949\u092b\u094d\u091f\u0935\u0947\u092f\u0930", 0.65)
        self.assertEqual(r_dev.script, "devanagari")
        self.assertEqual(r_dev.recognizer, "paddle_ch")
        self.assertEqual(r_dev.flag, "LOW_CONF_DEVANAGARI")

        r_unk = route_script_from_scores("", 0.10, "", 0.05)
        self.assertEqual(r_unk.recognizer, "QUARANTINE")

    def test_trocr_resize_devanagari_assert_and_token_schema(self) -> None:
        wide_crop = np.zeros((20, 1200, 3), dtype=np.uint8)
        resized = resize_for_trocr(wide_crop)
        self.assertLessEqual(resized.shape[1], 600)
        self.assertLessEqual(resized.shape[0], 100)

        normal_crop = np.zeros((40, 160, 3), dtype=np.uint8)
        resized_norm = resize_for_trocr(normal_crop)
        self.assertEqual(resized_norm.shape[0], 100)
        self.assertLessEqual(resized_norm.shape[1], 600)

        with self.assertRaises(AssertionError):
            run_trocr_on_crop(normal_crop, None, None, script="devanagari")

        tok_keep = build_token("COCOMO", [0, 0, 50, 20], 0.0, False, 0.91, "paddle_en", "latin")
        tok_drop = build_token("mistake", [0, 25, 60, 45], 0.0, True, 0.88, "trocr", "latin")
        for key in ("text", "bbox", "baseline_dy", "strike", "conf", "source", "script"):
            self.assertIn(key, tok_keep)
        self.assertTrue(tok_keep["glossary_protected"])
        filtered = filter_tokens_for_grading([tok_keep, tok_drop])
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["text"], "COCOMO")

    def test_strikethrough_and_sup_sub(self) -> None:
        img = np.full((30, 120), 255, dtype=np.uint8)
        cv2.line(img, (5, 15), (115, 15), 0, thickness=2)
        self.assertTrue(detect_strikethrough(img))
        self.assertEqual(classify_sup_sub(-0.30, 0.55), "sup")
        self.assertEqual(classify_sup_sub(0.30, 0.55), "sub")
        self.assertEqual(classify_sup_sub(0.0, 1.0), "normal")


if __name__ == "__main__":
    unittest.main()

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import numpy as np

from finger_word_detector import Word, find_pointed_words, run


def bbox(x_min: float, y_min: float, x_max: float, y_max: float) -> list[list[float]]:
    return [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max],
    ]


class WordSelectionTests(unittest.TestCase):
    def test_prefers_word_above_finger_over_closer_overlapping_word(self):
        fingertip = (619, 1047)
        words = [
            Word("Lily", bbox(570.3, 1026.0, 612.0, 1058.0), 0.99),
            Word("Answer", bbox(547.2, 987.0, 614.3, 1026.0), 0.99),
            Word("the", bbox(625.5, 987.0, 659.0, 1026.0), 0.95),
        ]

        ranked = find_pointed_words(fingertip, words, top_n=3)

        self.assertEqual([word.text for word, _ in ranked], ["Answer", "the", "Lily"])

    def test_falls_back_to_touching_word_when_no_nearby_north_candidate_exists(self):
        fingertip = (100, 100)
        words = [
            Word("Touching", bbox(80, 90, 120, 110), 0.95),
            Word("FarAbove", bbox(82, 10, 118, 30), 0.99),
        ]

        ranked = find_pointed_words(fingertip, words, top_n=2)

        self.assertEqual(ranked[0][0].text, "Touching")

    def test_uses_distance_fallback_when_no_word_is_above_or_touching(self):
        fingertip = (100, 100)
        words = [
            Word("Left", bbox(40, 130, 70, 150), 0.90),
            Word("Right", bbox(115, 135, 140, 155), 0.90),
        ]

        ranked = find_pointed_words(fingertip, words, top_n=2)

        self.assertEqual(ranked[0][0].text, "Right")

    def test_run_writes_json_word_list_to_sibling_file(self):
        words = [
            Word("Answer", bbox(45, 20, 95, 50), 0.98),
            Word("Lily", bbox(48, 52, 90, 85), 0.95),
        ]
        image = np.zeros((120, 100, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = f"{tmpdir}/sample.jpg"
            with open(image_path, "wb") as fh:
                fh.write(b"fake-image")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                patch("finger_word_detector.cv2.imread", return_value=image),
                patch("finger_word_detector.detect_fingertip_with_method", return_value=((60, 60), "mediapipe")),
                patch("finger_word_detector.detect_words", return_value=words),
                patch("finger_word_detector.annotate_image", return_value=image),
                patch("finger_word_detector.cv2.imwrite", return_value=True),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = run(
                    image_path=image_path,
                    languages=["en"],
                    debug=True,
                    top_n=2,
                    json_output=True,
                )

            self.assertEqual(code, 0)
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(stdout.getvalue(), "")

            json_path = f"{tmpdir}/sample.json"
            with open(json_path, encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload, ["Answer", "Lily"])

    def test_run_keeps_errors_on_stderr_in_json_mode(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = run(
                image_path="/tmp/does-not-exist-finger-word-detector.jpg",
                languages=["en"],
                json_output=True,
            )

        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("Error: file not found:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

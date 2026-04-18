import unittest

from finger_word_detector import Word, find_pointed_words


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


if __name__ == "__main__":
    unittest.main()

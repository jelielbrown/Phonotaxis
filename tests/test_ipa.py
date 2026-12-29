import unittest
from src.ipa import arpabet_to_ipa, get_stress_pattern

class TestIPA(unittest.TestCase):
    def test_basic_transcription(self):
        pronunciation = ["K", "AE1", "T"]
        self.assertEqual(
            arpabet_to_ipa(pronunciation),
            "/kæt/"
        )

    def test_unstressed_vowel(self):
        pronunciation = ["AH0", "B", "AW1", "T"]
        self.assertEqual(
            arpabet_to_ipa(pronunciation),
            "/əbaʊt/"
        )

    def test_rhotic_vowel(self):
        pronunciation = ["B", "ER1", "D"]
        self.assertEqual(
            arpabet_to_ipa(pronunciation),
            "/bɝd/"
        )

    def test_stress_pattern(self):
        pronunciation = [
            "S", "EH1", "K", "Y",
            "AH0", "L", "AY2", "N"
        ]
        self.assertEqual(
            get_stress_pattern(pronunciation),
            [1, 0, 2]
        )

    def test_unknown_phoneme(self):
        with self.assertRaises(ValueError):
            arpabet_to_ipa(["INVALID"])

if __name__ == "__main__":
    unittest.main()
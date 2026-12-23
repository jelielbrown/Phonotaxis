import unittest
from src.tokenizer import PhonemeTokenizer

class TestPhonemeTokenizer(unittest.TestCase):
    def setUp(self):
        self.tokenizer = PhonemeTokenizer(
            ["K", "AE1", "T"]
        )
    def test_special_tokens(self):
        self.assertEqual(self.tokenizer.pad_id, 0)
        self.assertEqual(self.tokenizer.start_id, 1)
        self.assertEqual(self.tokenizer.end_id, 2)
    def test_encoding(self):
        encoded = self.tokenizer.encode(
            ["K", "AE1", "T"]
        )
        self.assertEqual(encoded, [1, 4, 3, 5, 2])
    def test_decoding(self):
        decoded = self.tokenizer.decode(
            [1, 4, 3, 5, 2]
        )
        self.assertEqual(decoded, ["K", "AE1", "T"])
    def test_round_trip(self):
        original = ["K", "AE1", "T"]
        encoded = self.tokenizer.encode(original)
        decoded = self.tokenizer.decode(encoded)
        self.assertEqual(original, decoded)

if __name__ == "__main__":
    unittest.main()
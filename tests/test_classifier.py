import tempfile
import unittest
from pathlib import Path

from classifier import NaiveBayesTextClassifier, load_model, save_model


EXAMPLES = (
    ("claim your prize and click now", 1),
    ("verify your account password urgently", 1),
    ("meeting notes are ready for review", 0),
    ("the project agenda is attached", 0),
)


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.model = NaiveBayesTextClassifier.train(EXAMPLES)

    def test_learns_simple_separated_training_examples(self):
        for text, expected in EXAMPLES:
            with self.subTest(text=text):
                self.assertEqual(self.model.predict(text), expected)

    def test_json_round_trip_preserves_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_model(self.model, path)
            loaded = load_model(path)
        for text, expected in EXAMPLES:
            with self.subTest(text=text):
                self.assertEqual(loaded.predict(text), expected)

    def test_model_save_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                save_model(self.model, path)
            self.assertEqual(path.read_text(encoding="utf-8"), "existing")

    def test_invalid_non_json_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_bytes(b"not a JSON model")
            with self.assertRaisesRegex(ValueError, "valid UTF-8 JSON"):
                load_model(path)

    def test_invalid_model_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text('{"schema": 999}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid structure"):
                load_model(path)


if __name__ == "__main__":
    unittest.main()

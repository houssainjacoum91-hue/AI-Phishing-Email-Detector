import importlib.util
import tempfile
import unittest
from pathlib import Path

from app import MAX_EMAIL_CHARS, create_app, validate_submission
from classifier import NaiveBayesTextClassifier, save_model


EXAMPLES = (
    ("claim your prize and click now", 1),
    ("verify your account password urgently", 1),
    ("meeting notes are ready for review", 0),
    ("the project agenda is attached", 0),
)


class SubmissionValidationTests(unittest.TestCase):
    def setUp(self):
        self.model = NaiveBayesTextClassifier.train(EXAMPLES)

    def test_missing_or_blank_text_is_rejected(self):
        for value in ("", "  ", None):
            with self.subTest(value=value):
                prediction, error = validate_submission(self.model, value)
                self.assertIsNone(prediction)
                self.assertIn("Enter text", error)

    def test_over_limit_text_is_rejected(self):
        prediction, error = validate_submission(
            self.model, "a" * (MAX_EMAIL_CHARS + 1)
        )
        self.assertIsNone(prediction)
        self.assertIn("too long", error)

    def test_valid_text_returns_demo_label(self):
        prediction, error = validate_submission(self.model, EXAMPLES[0][0])
        self.assertIsNone(error)
        self.assertIn("Demonstration label", prediction)

    def test_missing_model_has_clear_training_guidance(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.json"
            with self.assertRaisesRegex(FileNotFoundError, "python train.py"):
                create_app(missing_path)


@unittest.skipUnless(
    importlib.util.find_spec("flask"),
    "Flask is not installed; HTTP route tests require the declared dependency",
)
class FlaskRouteTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model_path = Path(self.directory.name) / "model.json"
        save_model(NaiveBayesTextClassifier.train(EXAMPLES), self.model_path)
        self.app = create_app(self.model_path)
        self.app.testing = True
        self.client = self.app.test_client()

    def test_debug_is_off_by_default(self):
        self.assertFalse(self.app.debug)

    def test_form_handles_valid_missing_and_oversized_input(self):
        valid = self.client.post("/", data={"email": EXAMPLES[0][0]})
        missing = self.client.post("/", data={})
        oversized = self.client.post(
            "/", data={"email": "x" * (MAX_EMAIL_CHARS + 1)}
        )
        self.assertEqual(valid.status_code, 200)
        self.assertIn(b"Demonstration label", valid.data)
        self.assertEqual(missing.status_code, 400)
        self.assertIn(b"Enter text", missing.data)
        self.assertEqual(oversized.status_code, 400)
        self.assertIn(b"too long", oversized.data)


if __name__ == "__main__":
    unittest.main()

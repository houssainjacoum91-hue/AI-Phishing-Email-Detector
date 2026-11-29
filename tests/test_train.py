import tempfile
import unittest
from pathlib import Path

from classifier import NaiveBayesTextClassifier, load_model
from train import SYNTHETIC_HOLDOUT, TRAINING_EXAMPLES, evaluate_counts, main


class TrainingTests(unittest.TestCase):
    def test_training_and_synthetic_holdout_are_disjoint(self):
        training_texts = {text for text, _ in TRAINING_EXAMPLES}
        holdout_texts = {text for text, _ in SYNTHETIC_HOLDOUT}
        self.assertTrue(training_texts)
        self.assertTrue(holdout_texts)
        self.assertTrue(training_texts.isdisjoint(holdout_texts))

    def test_holdout_counts_cover_only_holdout_examples(self):
        model = NaiveBayesTextClassifier.train(TRAINING_EXAMPLES)
        counts = evaluate_counts(model, SYNTHETIC_HOLDOUT)
        self.assertEqual(sum(counts.values()), len(SYNTHETIC_HOLDOUT))

    def test_training_writes_only_to_explicit_path(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            self.assertEqual(main(["--output", str(output)]), 0)
            self.assertTrue(output.is_file())
            self.assertEqual(
                load_model(output).predict(TRAINING_EXAMPLES[0][0]),
                TRAINING_EXAMPLES[0][1],
            )

    def test_training_does_not_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            output.write_text("keep", encoding="utf-8")
            with self.assertRaises(SystemExit) as result:
                main(["--output", str(output)])
            self.assertEqual(result.exception.code, 2)
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()

import argparse
from pathlib import Path

from classifier import NaiveBayesTextClassifier, save_model


TRAINING_EXAMPLES = (
    ("claim your prize now and click the link", 1),
    ("verify your account password immediately", 1),
    ("urgent account suspended confirm your details", 1),
    ("meeting agenda for the project review", 0),
    ("please find the notes from our meeting", 0),
    ("the project report is attached for review", 0),
)

SYNTHETIC_HOLDOUT = (
    ("your account needs urgent password verification", 1),
    ("click now to claim your free prize", 1),
    ("the meeting notes are ready for review", 0),
    ("please review the project agenda", 0),
)


def evaluate_counts(model, examples):
    counts = {"true_positive": 0, "true_negative": 0, "false_positive": 0, "false_negative": 0}
    for text, expected in examples:
        predicted = model.predict(text)
        if expected == 1 and predicted == 1:
            counts["true_positive"] += 1
        elif expected == 0 and predicted == 0:
            counts["true_negative"] += 1
        elif expected == 0:
            counts["false_positive"] += 1
        else:
            counts["false_negative"] += 1
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train a small toy text classifier and save a JSON model."
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new model path; existing files are never overwritten",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists; choose a new path")

    model = NaiveBayesTextClassifier.train(TRAINING_EXAMPLES)
    save_model(model, args.output)
    counts = evaluate_counts(model, SYNTHETIC_HOLDOUT)
    print("Saved toy model to {}".format(args.output))
    print(
        "Synthetic holdout counts only (not real-world performance): "
        "TP={true_positive}, TN={true_negative}, "
        "FP={false_positive}, FN={false_negative}".format(**counts)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

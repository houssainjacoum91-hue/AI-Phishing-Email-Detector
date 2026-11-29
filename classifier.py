import json
import math
import re
from collections import Counter
from pathlib import Path


MODEL_SCHEMA = 1
MAX_MODEL_BYTES = 1000000
TOKEN_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)


def tokenize(text):
    return TOKEN_PATTERN.findall(text.casefold())


class NaiveBayesTextClassifier:
    def __init__(self, class_counts, token_counts, vocabulary):
        self.class_counts = class_counts
        self.token_counts = token_counts
        self.vocabulary = set(vocabulary)

    @classmethod
    def train(cls, examples):
        class_counts = Counter()
        token_counts = {0: Counter(), 1: Counter()}
        vocabulary = set()

        for text, label in examples:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("training text must be a non-empty string")
            if type(label) is not int or label not in (0, 1):
                raise ValueError("training labels must be integer 0 or 1")
            class_counts[label] += 1
            tokens = tokenize(text)
            token_counts[label].update(tokens)
            vocabulary.update(tokens)

        if set(class_counts) != {0, 1} or not vocabulary:
            raise ValueError("training data must contain both labels and tokens")
        return cls(class_counts, token_counts, vocabulary)

    def predict(self, text):
        tokens = tokenize(text)
        total_messages = sum(self.class_counts.values())
        vocabulary_size = max(len(self.vocabulary), 1)
        scores = {}
        for label in (0, 1):
            counts = self.token_counts[label]
            token_total = sum(counts.values())
            score = math.log(self.class_counts[label] / total_messages)
            denominator = token_total + vocabulary_size
            for token in tokens:
                score += math.log((counts.get(token, 0) + 1) / denominator)
            scores[label] = score
        return 1 if scores[1] > scores[0] else 0

    def to_dict(self):
        return {
            "schema": MODEL_SCHEMA,
            "class_counts": {
                str(label): self.class_counts[label] for label in (0, 1)
            },
            "token_counts": {
                str(label): dict(sorted(self.token_counts[label].items()))
                for label in (0, 1)
            },
            "vocabulary": sorted(self.vocabulary),
        }

    @classmethod
    def from_dict(cls, data):
        expected_keys = {"schema", "class_counts", "token_counts", "vocabulary"}
        if not isinstance(data, dict) or set(data) != expected_keys:
            raise ValueError("model JSON has an invalid structure")
        if type(data["schema"]) is not int or data["schema"] != MODEL_SCHEMA:
            raise ValueError("unsupported model schema")

        class_counts = data["class_counts"]
        token_counts = data["token_counts"]
        vocabulary = data["vocabulary"]
        if not isinstance(class_counts, dict) or set(class_counts) != {"0", "1"}:
            raise ValueError("model class counts are invalid")
        if any(type(value) is not int or value <= 0 for value in class_counts.values()):
            raise ValueError("model class counts must be positive integers")
        if not isinstance(vocabulary, list) or not vocabulary:
            raise ValueError("model vocabulary is invalid")
        if (
            len(vocabulary) > 50000
            or any(not isinstance(token, str) or not token for token in vocabulary)
            or len(set(vocabulary)) != len(vocabulary)
        ):
            raise ValueError("model vocabulary entries are invalid")
        if not isinstance(token_counts, dict) or set(token_counts) != {"0", "1"}:
            raise ValueError("model token counts are invalid")

        parsed_counts = {}
        vocabulary_set = set(vocabulary)
        for label in (0, 1):
            label_counts = token_counts[str(label)]
            if not isinstance(label_counts, dict):
                raise ValueError("model token counts must be objects")
            if any(
                token not in vocabulary_set
                or type(count) is not int
                or count < 0
                for token, count in label_counts.items()
            ):
                raise ValueError("model token counts contain invalid entries")
            parsed_counts[label] = Counter(label_counts)

        return cls(
            {int(label): count for label, count in class_counts.items()},
            parsed_counts,
            vocabulary,
        )


def save_model(model, path):
    path = Path(path)
    serialized = json.dumps(model.to_dict(), sort_keys=True, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as model_file:
        model_file.write(serialized)


def load_model(path):
    path = Path(path)
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise ValueError("model JSON exceeds the 1 MB size limit")
    try:
        with path.open("r", encoding="utf-8") as model_file:
            data = json.load(model_file)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("model file is not valid UTF-8 JSON") from exc
    return NaiveBayesTextClassifier.from_dict(data)

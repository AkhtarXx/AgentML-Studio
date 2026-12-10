"""Evaluate the same sparse span extractor on SQuAD 1.1 question answering."""

import argparse
import hashlib
import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np

from studio.span_extraction import TextSpanExtractor


SOURCE = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"


def answers_from(path):
    source = json.loads(path.read_text(encoding="utf-8"))
    examples, answers, articles = [], [], []
    for article in source["data"]:
        for paragraph in article["paragraphs"]:
            for item in paragraph["qas"]:
                examples.append((paragraph["context"], item["question"]))
                answers.append(item["answers"])
                articles.append(article["title"])
    return examples, answers, articles


def normalized(text):
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def evaluate_span(predicted, references):
    tokens = normalized(predicted)
    predicted_counts = Counter(tokens)
    f1, exact = 0., False
    for reference in references:
        answer = normalized(reference["text"])
        hits = sum((predicted_counts & Counter(answer)).values())
        if hits:
            f1 = max(f1, 2 * hits / (len(tokens) + len(answer)))
        exact |= tokens == answer
    return f1, exact


def best_sentence(context, question):
    keywords = set(normalized(question)) - {"what", "why", "who", "which", "how", "in", "to", "of",
                                             "on", "for", "is", "was", "did", "does", "and"}
    sentences = re.split(r"(?<=[.!?])\s+", context)
    return max(sentences, key=lambda sentence: (len(keywords.intersection(normalized(sentence))), -len(sentence)))


def replay(root, train_cap, validation_cap):
    from sklearn.model_selection import GroupShuffleSplit

    train_path, dev_path = (root / name for name in ("train-v1.1.json", "dev-v1.1.json"))
    train, references, articles = answers_from(train_path)
    test, answers, test_articles = answers_from(dev_path)
    if not set(articles).isdisjoint(test_articles):
        raise ValueError("SQuAD training and official development articles overlap")
    fit, validation = next(GroupShuffleSplit(n_splits=1, test_size=.12, random_state=42).split(train, groups=articles))
    rng = np.random.default_rng(42)
    fit = rng.choice(fit, min(train_cap, len(fit)), replace=False)
    validation = rng.choice(validation, min(validation_cap, len(validation)), replace=False)

    def model(indices):
        rows = [train[i] for i in indices]
        gold = []
        for i in indices:
            answer = references[i][0]
            start = answer["answer_start"]
            end = start + len(answer["text"])
            gold.append((start, end) if train[i][0][start:end] == answer["text"] else None)
        return TextSpanExtractor().fit(rows, gold)

    validation_examples = [train[i] for i in validation]
    fitted = model(fit)
    sums = {}
    for row, i in zip(fitted.predict_candidates(validation_examples), validation, strict=True):
        row["question_overlap_sentence"] = best_sentence(*train[i])
        for name, predicted in row.items():
            sums[name] = sums.get(name, 0.) + evaluate_span(predicted, references[i])[0]
    scores = {name: value / len(validation) for name, value in sums.items()}
    selected = max(scores, key=scores.get)
    inference = model(np.r_[fit, validation])
    metrics = []
    sentence_baseline = []
    for (context, question), item, row in zip(test, answers, inference.predict_candidates(test), strict=True):
        sentence = best_sentence(context, question)
        row["question_overlap_sentence"] = sentence
        metrics.append(evaluate_span(row[selected], item))
        sentence_baseline.append(evaluate_span(sentence, item)[0])
    fingerprints = {}
    for path in (train_path, dev_path):
        with path.open("rb") as stream:
            fingerprints[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "dataset": "SQuAD 1.1", "source": SOURCE, "input_sha256": fingerprints,
        "available_training_examples": len(train), "sampled_fit_examples": len(fit),
        "sampled_validation_examples": len(validation), "aligned_refit_examples": inference.training_examples,
        "development_examples": len(test), "validation_split_unit": "Wikipedia article",
        "selected": selected, "validation_f1": scores, "development_f1": float(np.mean([row[0] for row in metrics])),
        "development_exact_match": float(np.mean([row[1] for row in metrics])),
        "development_question_overlap_sentence_f1": float(np.mean(sentence_baseline)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--train-examples", type=int, default=7000)
    parser.add_argument("--validation-examples", type=int, default=1500)
    args = parser.parse_args()
    print(json.dumps(replay(args.data, args.train_examples, args.validation_examples), indent=2, allow_nan=False))

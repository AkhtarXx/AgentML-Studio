"""Fit lexical start, end and membership scores for extractive text spans."""

import re

import numpy as np


TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def locate_answer(text, answer):
    """Find a nonblank answer with case and whitespace tolerance."""
    terms = answer.split()
    if not terms:
        return None
    pattern = r"\s+".join(re.escape(term) for term in terms)
    exact = text.find(answer.strip())
    if exact >= 0:
        return exact, exact + len(answer.strip())
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return match.span() if match else None


def token_features(text, query):
    tokens = list(TOKEN.finditer(text))
    words = [token.group().lower() for token in tokens]
    question = [match.group().lower() for match in TOKEN.finditer(query) if match.group().isalnum()]
    condition = "_".join(question[:2]) if question[:2] in (["how", "many"], ["how", "much"], ["how", "long"]) else (
        question[0] if question else ""
    )
    keywords = set(question) - {"the", "a", "and", "of", "to", "in", "what", "which", "is", "was",
                                "at", "on", "who", "did", "does", "when", "where", "how", "for"}
    related = [index for index, word in enumerate(words) if word in keywords]
    nearest = np.searchsorted(related, np.arange(len(words))) if related else None
    for index, (token, word) in enumerate(zip(tokens, words)):
        before = words[index - 1] if index else "<begin>"
        after = words[index + 1] if index + 1 < len(words) else "<end>"
        lexical = [f"w={word}", f"left={before}", f"right={after}", f"lw={before}:{word}", f"wr={word}:{after}"]
        shape = [f"length={min(len(word), 12)}", f"rank={min(index, 6)}",
                 f"tail={min(len(words) - index - 1, 6)}", f"position={min(9, 10 * index // len(words))}"]
        if token.group().istitle():
            shape.append("titlecase")
        if word.isdigit():
            shape.append("number")
        if not word.isalnum():
            shape.append("punctuation")
        if word.isalpha():
            lexical.extend([f"prefix={word[:3]}", f"suffix={word[-3:]}"])
        if nearest is not None:
            location = nearest[index]
            left = min(index - related[location - 1], 12) if location else 13
            right = min(related[location] - index, 12) if location < len(related) else 13
            shape.extend([f"left_query={left}", f"right_query={right}"])
        base = lexical + shape
        yield base + [f"{condition}|{feature}" for feature in base]


def span_indices(start, end, member, *, max_tokens=64):
    """Decode ordered endpoints and compare direct and overlap-aware spans."""
    length = len(start)
    if length == 0:
        raise ValueError("Span decoding requires at least one token")
    if max_tokens < 1:
        raise ValueError("Maximum span length must be positive")
    starts = np.arange(length)[:, None]
    ends = starts + np.arange(min(length, max_tokens))
    allowed = ends < length
    rows = np.broadcast_to(starts, ends.shape)[allowed]
    columns = ends[allowed]
    widths = columns - rows + 1
    boundary = start[rows] + end[columns]
    prefix = np.r_[0., np.cumsum(np.clip(member, -4., 4.))]
    combined = boundary + .45 * (prefix[columns + 1] - prefix[rows]) / np.sqrt(widths)
    top_count = min(24, len(combined))
    top = np.argpartition(-combined, top_count - 1)[:top_count]
    top = top[np.lexsort((top, -combined[top]))]
    weights = np.exp(combined[top] - combined[top[0]])
    first, last, count = rows[top], columns[top], widths[top]
    intersection = np.maximum(0, np.minimum(last[:, None], last) - np.maximum(first[:, None], first) + 1)
    overlap = intersection / (count[:, None] + count - intersection)
    choices = {
        "boundaries": int(np.argmax(boundary)),
        "membership": int(np.argmax(combined)),
        "expected_overlap": int(top[np.argmax(overlap @ weights)]),
    }
    return {name: (rows[index], columns[index]) for name, index in choices.items()}


class TextSpanExtractor:
    """Sparse span predictor with character offsets into the original document."""

    def __init__(self, *, feature_bits=18, seed=42):
        from sklearn.feature_extraction import FeatureHasher

        self.vectorizer = FeatureHasher(n_features=2**feature_bits, input_type="string", dtype=np.float32,
                                        alternate_sign=False)
        self.seed = seed

    def fit(self, examples, answers):
        from sklearn.linear_model import SGDClassifier

        label_blocks = []

        def features():
            for (text, query), answer in zip(examples, answers, strict=True):
                if answer is None:
                    continue
                start, end = answer
                tokens = list(TOKEN.finditer(text))
                targets = np.zeros((len(tokens), 3), dtype=np.int8)
                inside = [index for index, token in enumerate(tokens) if token.end() > start and token.start() < end]
                if not inside:
                    continue
                targets[inside[0], 0] = 1
                targets[inside[-1], 1] = 1
                targets[inside, 2] = 1
                label_blocks.append(targets)
                yield from token_features(text, query)

        matrix = self.vectorizer.transform(features())
        labels = np.concatenate(label_blocks)
        if np.any(labels.sum(axis=0) == len(labels)):
            raise ValueError("Span learning requires both answer and nonanswer examples")
        self.models = [
            SGDClassifier(loss="log_loss", penalty="l2", alpha=3e-6, max_iter=22, tol=.0002,
                          random_state=self.seed, average=True).fit(matrix, labels[:, column])
            for column in range(3)
        ]
        self.training_examples = len(label_blocks)
        return self

    def predict_candidates(self, examples, *, batch_size=192):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        for offset in range(0, len(examples), batch_size):
            batch = examples[offset:offset + batch_size]
            token_lists = [list(TOKEN.finditer(text)) for text, _ in batch]
            if any(token_lists):
                matrix = self.vectorizer.transform(feature for text, query in batch
                                                   for feature in token_features(text, query))
                logits = [model.decision_function(matrix) for model in self.models]
            head = 0
            for (text, _), tokens in zip(batch, token_lists, strict=True):
                predictions = {"full_text": text.strip()}
                if tokens:
                    tail = head + len(tokens)
                    decoded = span_indices(*(scores[head:tail] for scores in logits))
                    predictions.update({name: text[tokens[first].start():tokens[last].end()]
                                        for name, (first, last) in decoded.items()})
                    head = tail
                else:
                    predictions.update(dict.fromkeys(("boundaries", "membership", "expected_overlap"), ""))
                yield predictions

"""Predict pair preferences with an exact response-order symmetry."""

import re
from dataclasses import dataclass

import numpy as np


SWAPPED_CLASSES = np.array([1, 0, 2])
WORDS = re.compile(r"\w+", re.UNICODE)
LIST_ITEMS = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s)", re.MULTILINE)
LINKS = re.compile(r"https?://|\[[^\]\n]+\]\(")
REFUSAL = re.compile(r"\b(?:i (?:can't|cannot|can not|am unable)|i'm sorry|i am sorry|unable to assist)\b", re.I)
AFFIRMATIVE = re.compile(r"^\s*(?:yes|sure|certainly|absolutely|of course|you're right)\b", re.I)
TECHNICAL = frozenset({"code", "python", "sql", "javascript", "function", "algorithm", "program", "debug", "script"})
BRIEF = frozenset({"brief", "short", "concise", "summarize", "one", "sentence"})


@dataclass(frozen=True)
class PreferencePair:
    prompt: tuple[str, ...]
    answer_a: tuple[str, ...]
    answer_b: tuple[str, ...]

    def swapped(self):
        return PreferencePair(self.prompt, self.answer_b, self.answer_a)


def _word_list(text):
    return WORDS.findall(text.lower())


def _answer_stats(parts, prompt_words, last_prompt_words):
    text = "\n".join(parts)
    words = _word_list(text)
    vocab = set(words)
    last_words = set(_word_list(parts[-1])) if parts else set()
    character_counts = [
        len(text), len(words), len(parts), text.count("\n"), text.count("!"), text.count("?"),
        text.count("**"), text.count("```"), text.count("#"), len(LIST_ITEMS.findall(text)),
        len(LINKS.findall(text)), sum(ch.isdigit() for ch in text), sum(ch.isupper() for ch in text),
        sum(ord(ch) > 127 for ch in text),
        sum(0x1F300 <= ord(ch) <= 0x1FAFF for ch in text),
    ]
    return np.r_[np.log1p(character_counts), len(vocab) / max(len(words), 1),
                 len(vocab & prompt_words) / max(len(prompt_words), 1),
                 len(vocab & prompt_words) / max(len(vocab), 1),
                 len(last_words & last_prompt_words) / max(len(last_prompt_words), 1),
                 bool(REFUSAL.search(text[:350])), bool(AFFIRMATIVE.search(text[:100]))], vocab


def _numeric_row(pair):
    prompt = "\n".join(pair.prompt)
    prompt_words = set(_word_list(prompt))
    last_prompt_words = set(_word_list(pair.prompt[-1])) if pair.prompt else set()
    left, words_a = _answer_stats(pair.answer_a, prompt_words, last_prompt_words)
    right, words_b = _answer_stats(pair.answer_b, prompt_words, last_prompt_words)
    shared = [
        np.log1p(len(prompt)), np.log1p(len(prompt_words)), np.log1p(len(pair.prompt)), prompt.endswith("?"),
        bool(prompt_words & TECHNICAL), bool(prompt_words & BRIEF),
        len(words_a & words_b) / max(len(words_a | words_b), 1),
        pair.answer_a == pair.answer_b,
    ]
    delta = left - right
    return np.r_[shared, left, right, delta, np.abs(delta)], np.r_[shared, right, left, -delta, np.abs(delta)]


def _limited(parts, limit=2800):
    text = "\n".join(parts)
    if len(text) > limit:
        half = limit // 2
        return text[:half] + "\n" + text[-half:]
    return text


def pair_features(pairs, *, lexical=True):
    """Build paired feature matrices with the same columns in both orders."""
    if not len(pairs):
        raise ValueError("Expected at least one preference pair")
    numeric = tuple(np.asarray(rows, dtype=np.float32) for rows in zip(*(_numeric_row(pair) for pair in pairs)))
    if not lexical:
        return numeric, None

    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import HashingVectorizer

    vectorizer = HashingVectorizer(n_features=2**17, ngram_range=(1, 2), dtype=np.float32, alternate_sign=False)
    prompt = vectorizer.transform(_limited(pair.prompt) for pair in pairs)
    left = vectorizer.transform(_limited(pair.answer_a) for pair in pairs)
    right = vectorizer.transform(_limited(pair.answer_b) for pair in pairs)
    overlap_left, overlap_right = prompt.multiply(left), prompt.multiply(right)
    # Numeric counts already use log transforms. The shared factor keeps complementing text signals.
    direct = hstack([prompt, left, right, overlap_left, overlap_right, csr_matrix(numeric[0] * .2)], format="csr")
    swapped = hstack([prompt, right, left, overlap_right, overlap_left, csr_matrix(numeric[1] * .2)], format="csr")
    return numeric, (direct, swapped)


def symmetrized(direct, swapped):
    """Average pair probabilities after assigning the swapped wins to the original sides."""
    direct, swapped = np.asarray(direct), np.asarray(swapped)
    if direct.ndim != 2 or direct.shape[1] != 3 or swapped.shape != direct.shape:
        raise ValueError("Expected aligned matrices of A, B and tie probabilities")
    return .5 * (direct + swapped[:, SWAPPED_CLASSES])


class PairwisePreference:
    """Train numerical and lexical pair models with both orientations of each example."""

    def __init__(self, *, rounds=250, threads=2, alpha=2e-5, seed=42):
        self.rounds, self.threads, self.alpha, self.seed = rounds, threads, alpha, seed

    def fit(self, train, outcomes, indices):
        from lightgbm import LGBMClassifier
        from scipy.sparse import vstack
        from sklearn.linear_model import SGDClassifier

        numeric, lexical = train
        labels = np.asarray(outcomes)[indices]
        if not np.array_equal(np.unique(labels), [0, 1, 2]):
            raise ValueError("Training requires examples of both wins and ties")
        doubled = np.r_[labels, SWAPPED_CLASSES[labels]]
        self.prior = np.bincount(doubled, minlength=3) / len(doubled)
        self.style_model = LGBMClassifier(
            n_estimators=self.rounds, num_leaves=31, min_child_samples=110, learning_rate=.055,
            verbosity=-1, n_jobs=self.threads, deterministic=True, force_col_wise=True, random_state=self.seed,
        ).fit(np.concatenate([view[indices] for view in numeric]), doubled)
        self.lexical_model = SGDClassifier(
            loss="log_loss", alpha=self.alpha, random_state=self.seed, average=True, max_iter=14, tol=None,
        ).fit(vstack([view[indices] for view in lexical], format="csr"), doubled)
        return self

    def predict_candidates(self, features, indices=None):
        numeric, lexical = features
        if indices is not None:
            numeric = tuple(view[indices] for view in numeric)
            lexical = tuple(view[indices] for view in lexical)
        # Training uses unnamed arrays. Converting tree feature views to lists would raise memory use.
        style = symmetrized(*(self.style_model.predict_proba(view, validate_features=False) for view in numeric))
        words = symmetrized(*(self.lexical_model.predict_proba(view) for view in lexical))
        return {"class_prior": np.broadcast_to(self.prior, style.shape), "style": style, "lexical": words,
                "blend": .5 * (style + words)}

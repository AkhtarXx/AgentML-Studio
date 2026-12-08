"""Learn token normalization from whole sentences without materializing a corpus."""

import csv
import io
import re
from collections import Counter
from datetime import date
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

from studio.normalization_templates import NumericTemplates


def _sentences(stream, labeled):
    reader = csv.reader(stream)
    header = next(reader, [])
    fields = ["sentence_id", "token_id", "before"] + (["after", "class"] if labeled else [])
    if not set(fields).issubset(header) or len(set(header)) != len(header):
        raise ValueError("Expected sentence_id, token_id and before columns, plus after and class for training")
    columns = [header.index(name) for name in fields]
    for identifier, group in groupby(reader, key=lambda row: row[columns[0]]):
        rows = [tuple(row[i] for i in columns[1:]) for row in group]
        if not identifier.isdecimal() or [row[0] for row in rows] != [str(i) for i in range(len(rows))]:
            raise ValueError(f"Expected contiguous token IDs in sentence {identifier!r}")
        yield int(identifier), rows


def read_sentences(path, *, labeled=False):
    path = Path(path)
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            files = [item for item in archive.namelist() if item.endswith(".csv") and not item.startswith("__MACOSX/")]
            if len(files) != 1:
                raise ValueError("Expected one CSV in the normalization archive")
            with archive.open(files[0]) as data, io.TextIOWrapper(data, encoding="utf-8-sig", newline="") as stream:
                yield from _sentences(stream, labeled)
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from _sentences(stream, labeled)


def _increment(counts, key, value):
    previous = counts.get(key)
    if previous is None:
        counts[key] = (value, 1)
    elif isinstance(previous, tuple):
        text, count = previous
        counts[key] = (text, count + 1) if value == text else Counter({text: count, value: 1})
    else:
        previous[value] += 1


def _neighbors(tokens, index):
    left = tokens[index - 1].casefold() if index else None
    right = tokens[index + 1].casefold() if index + 1 < len(tokens) else None
    return left, right


@lru_cache(maxsize=16384)
def _number(value, language, kind="cardinal"):
    from num2words import num2words

    result = num2words(value, lang=language, to=kind).replace("-", " ").replace(",", "")
    return result.replace(" and ", " ") if language == "en" else result


def rules(token, language, left=None):
    """Apply format-specific rules, leaving unsupported strings unchanged."""
    if re.fullmatch(r"0[0-9]{1,11}", token):
        return " ".join(_number(int(digit), language) for digit in token)
    if re.fullmatch(r"[+-]?[0-9]{1,12}", token):
        value = int(token)
        kind = "year" if language == "en" and 1000 <= value <= 2099 and left in {
            "in", "since", "during", "from", "until", "by",
        } else "cardinal"
        result = _number(value, language, kind)
        return (("plus " if language == "en" else "плюс ") if token.startswith("+") else "") + result
    if language != "en":
        return token
    ordinal = re.fullmatch(r"([0-9]{1,9})(st|nd|rd|th)", token, flags=re.IGNORECASE)
    if ordinal:
        return _number(int(ordinal[1]), "en", "ordinal")
    decimal = re.fullmatch(r"(-?[0-9]{1,12})\.([0-9]{1,8})", token)
    if decimal:
        integral = _number(int(decimal[1]), "en")
        if decimal[1] == "-0":
            integral = "minus zero"
        return integral + " point " + " ".join(_number(int(digit), "en") for digit in decimal[2])
    currency = re.fullmatch(r"([$£€])([0-9]{1,9})(?:\.([0-9]{2}))?", token)
    if currency:
        symbol, amount, minor = currency.groups()
        noun, subdivision = {"$": ("dollar", "cent"), "£": ("pound", "penny"), "€": ("euro", "cent")}[symbol]
        count = int(amount)
        result = _number(count, "en") + " " + noun + ("" if count == 1 else "s")
        if minor and int(minor):
            cents = int(minor)
            word = subdivision if cents == 1 else "pence" if symbol == "£" else "cents"
            result += " and " + _number(cents, "en") + " " + word
        return result
    iso = re.fullmatch(r"([0-9]{4})-([0-9]{2})-([0-9]{2})", token)
    if iso:
        try:
            when = date(*map(int, iso.groups()))
        except ValueError:
            return token
        months = ("january", "february", "march", "april", "may", "june", "july", "august",
                  "september", "october", "november", "december")
        return f"the {_number(when.day, 'en', 'ordinal')} of {months[when.month - 1]} {_number(when.year, 'en', 'year')}"
    return token


class TokenNormalizer:
    """Compare identity, token frequency, context, and context with format rules."""

    MODES = ("identity", "frequency", "context", "context_rules", "context_templates")

    def __init__(self, language):
        if language not in {"en", "ru"}:
            raise ValueError("Supported normalization languages are en and ru")
        self.language = language
        self.words = {}
        self.context = {}
        self.numeric_templates = NumericTemplates(language)
        self.selected = "identity"

    def predict(self, token, left=None, right=None, *, mode=None):
        mode = self.selected if mode is None else mode
        if mode == "identity":
            return token
        if mode in {"context", "context_rules", "context_templates"} and token in self.context:
            left_options, right_options = self.context[token]
            matches = [options[value] for value, options in ((left, left_options), (right, right_options))
                       if value in options]
            if matches:
                return max(matches)[2]
        if token in self.words:
            return self.words[token]
        if mode == "context_templates":
            template = self.numeric_templates.predict(token)
            return template if template is not None else rules(token, self.language, left)
        return rules(token, self.language, left) if mode == "context_rules" else token

    def predict_sentence(self, tokens):
        return [self.predict(token, *_neighbors(tokens, index)) for index, token in enumerate(tokens)]

    def fit(self, path):
        counts = {}
        self.words.clear()
        self.context.clear()
        train_tokens, train_sentences = 0, 0
        for sentence, rows in read_sentences(path, labeled=True):
            if sentence % 20 == 0:
                continue
            train_tokens += len(rows)
            train_sentences += 1
            for _, before, after, _ in rows:
                _increment(counts, before, after)
        ambiguous = {
            key for key, value in counts.items()
            if isinstance(value, Counter) and sum(count >= 3 for count in value.values()) >= 2
        }
        self.words = {
            key: max(value, key=lambda text: (value[text], key == text, text))
            if isinstance(value, Counter) else value[0] for key, value in counts.items()
        }
        del counts
        self.numeric_templates.fit(self.words)
        contexts = {token: ({}, {}) for token in ambiguous}
        for sentence, rows in read_sentences(path, labeled=True):
            if sentence % 20 == 0:
                continue
            tokens = [row[1] for row in rows]
            for index, (_, before, after, _) in enumerate(rows):
                if before in contexts:
                    for table, neighbor in zip(contexts[before], _neighbors(tokens, index), strict=True):
                        _increment(table, neighbor, after)
        for token, directions in contexts.items():
            for direction in directions:
                for neighbor, options in list(direction.items()):
                    if isinstance(options, Counter):
                        answer, occurrences = options.most_common(1)[0]
                        rate = occurrences / options.total()
                    else:
                        answer, occurrences = options
                        rate = 1.
                    if occurrences < 3 or rate < .8:
                        del direction[neighbor]
                    else:
                        direction[neighbor] = (rate, occurrences, answer)
            if any(directions):
                self.context[token] = directions

        totals = Counter()
        correct = {mode: Counter() for mode in self.MODES}
        validation_sentences = 0
        for sentence, rows in read_sentences(path, labeled=True):
            if sentence % 20:
                continue
            validation_sentences += 1
            tokens = [row[1] for row in rows]
            for index, (_, before, after, category) in enumerate(rows):
                left, right = _neighbors(tokens, index)
                groups = ["all", f"class:{category}"]
                if before != after:
                    groups.append("changed")
                if before not in self.words:
                    groups.append("unseen")
                    if before != after:
                        groups.append("unseen_changed")
                        groups.append(f"unseen_changed:{category}")
                totals.update(groups)
                for mode in self.MODES:
                    if self.predict(before, left, right, mode=mode) == after:
                        correct[mode].update(groups)
        if not train_tokens or not totals["all"]:
            raise ValueError("Expected training and validation sentences")
        rates = {mode: {group: hits[group] / total for group, total in totals.items()}
                 for mode, hits in correct.items()}
        self.selected = max(rates, key=lambda mode: rates[mode]["all"])
        return {
            "selected": self.selected, "training_tokens": train_tokens, "training_sentences": train_sentences,
            "validation_sentences": validation_sentences, "validation_counts": dict(totals),
            "validation_accuracy": rates, "unique_training_tokens": len(self.words),
            "numeric_templates": len(self.numeric_templates.templates),
        }

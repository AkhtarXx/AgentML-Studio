"""Induce bounded numeric verbalization templates from observed written pairs."""

import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice, product


_DIGITS = re.compile(r"([0-9]+)")


def _fields(token):
    if not token or len(token) > 40 or not any("0" <= char <= "9" for char in token):
        return None
    parts = _DIGITS.split(token)
    literals, digits = tuple(parts[::2]), parts[1::2]
    if not 1 <= len(digits) <= 3 or any(len(span) > 9 for span in digits):
        return None
    return literals, digits


def _signatures(literals, digits):
    # Keep leading-zero formats distinct and preserve every literal in the written form.
    sizes = tuple((min(len(value), 5), value.startswith("0") and len(value) > 1) for value in digits)
    yield literals, sizes
    if any(literals):
        yield literals, ()


@lru_cache(maxsize=65536)
def _spell(digits, lang, recipe):
    from num2words import num2words

    if recipe == "digits":
        return " ".join(_spell(digit, lang, "cardinal") for digit in digits)
    if recipe == "oh":
        return " ".join("oh" if digit == "0" else _spell(digit, lang, "cardinal") for digit in digits)
    if recipe == "letters":
        return " ".join("o" if digit == "0" else _spell(digit, lang, "cardinal") for digit in digits)
    if recipe == "month":
        month = int(digits)
        if not 1 <= month <= 12:
            return None
        if lang == "en":
            return ("january february march april may june july august september october november december"
                    .split()[month - 1])
        return ("января февраля марта апреля мая июня июля августа сентября октября ноября декабря"
                .split()[month - 1])
    kind, *case = recipe.split(":")
    settings = {}
    if case:
        settings = {"case": case[0], "gender": case[1]}
    try:
        result = num2words(int(digits), lang=lang, to="cardinal" if kind == "with_and" else kind, **settings)
    except (NotImplementedError, ValueError, OverflowError):
        return None
    result = result.replace("-", " ").replace(",", "")
    return result.replace(" and ", " ") if lang == "en" and recipe != "with_and" else result


def _spell_options(digits, lang):
    if lang == "en":
        modes = ["cardinal", "year", "ordinal", "with_and", "digits", "oh", "letters", "month"]
    else:
        modes = ["cardinal", "digits", "month", "ordinal"]
        modes.extend(f"{kind}:{case}:{gender}" for kind in ("cardinal", "ordinal")
                     for case in ("n", "g", "d", "a", "i", "p") for gender in ("m", "f", "n")
                     if case != "n" or gender != "m")
    spoken = {}
    for name in modes:
        if name == "year" and len(digits) not in {3, 4}:
            continue
        text = _spell(digits, lang, name)
        if text:
            spoken.setdefault(text, name)
    return spoken


def _extract_templates(after, digits, lang):
    padded = f" {after} "
    alternatives = []
    for index, field in enumerate(digits):
        matches = []
        for expected, recipe in _spell_options(field, lang).items():
            needle = f" {expected} "
            offset = padded.find(needle)
            while offset >= 0 and len(matches) < 16:
                matches.append((offset, offset + len(expected), index, recipe))
                offset = padded.find(needle, offset + 1)
        if not matches:
            return set()
        alternatives.append(matches)
    templates = set()
    for matches in islice(product(*alternatives), 128):
        position = 0
        template = []
        for start, end, index, recipe in sorted(matches):
            if start < position:
                break
            template.extend((after[position:start], (index, recipe)))
            position = end
        else:
            templates.add(tuple((*template, after[position:])))
    return templates


class NumericTemplates:
    """Learn a transformation only when multiple distinct tokens support it."""

    def __init__(self, language):
        self.language = language
        self.templates = {}

    def fit(self, vocabulary):
        counts = defaultdict(Counter)
        totals = Counter()
        for before, after in vocabulary.items():
            if before == after or len(after) > 110:
                continue
            fields = _fields(before)
            if fields is None:
                continue
            literals, digits = fields
            signatures = tuple(_signatures(literals, digits))
            for signature in signatures:
                totals[signature] += 1
            options = _extract_templates(after, digits, self.language)
            if options:
                for signature in signatures:
                    counts[signature].update(options)
        self.templates = {}
        for signature, votes in counts.items():
            best = max(votes, key=lambda template: (votes[template], repr(template)))
            if votes[best] >= 4 and votes[best] / totals[signature] >= .55:
                self.templates[signature] = best

    def predict(self, token):
        fields = _fields(token)
        if fields is None:
            return None
        literals, digits = fields
        for signature in _signatures(literals, digits):
            template = self.templates.get(signature)
            if template is None:
                continue
            result = [part if isinstance(part, str) else _spell(digits[part[0]], self.language, part[1])
                      for part in template]
            if all(part is not None for part in result):
                return "".join(result)
        return None

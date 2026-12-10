import numpy as np
import pytest

from studio.span_extraction import TextSpanExtractor, locate_answer, span_indices


def test_character_alignment_handles_whitespace_without_rewriting_text():
    text = "This was   GREAT! 🙂"
    start, end = locate_answer(text, "was great!")
    assert text[start:end] == "was   GREAT!"
    assert locate_answer(text, "an invented phrase") is None
    assert locate_answer(text, " \t ") is None


def test_decoders_only_return_ordered_spans_within_the_length_budget():
    start = np.array([0., 2., 4., 8., 9.])
    end = np.array([9., 8., 4., 2., 0.])
    choices = span_indices(start, end, np.ones(len(start)), max_tokens=2)
    assert all(0 <= first <= last < len(start) and last - first < 2 for first, last in choices.values())
    assert choices["boundaries"] == (1, 1)


def test_sparse_model_candidates_preserve_source_offsets_and_batch_order():
    pytest.importorskip("sklearn")
    examples = [("The green kite flew over the port.", "what flew"),
                ("An orange bird rested in a tree.", "what rested")] * 12
    targets = [locate_answer(source, answer)
               for (source, _), answer in zip(examples, ["green kite", "orange bird"] * 12)]
    model = TextSpanExtractor(feature_bits=12).fit(examples, targets)
    requests = [("A green kite flew   in the wind.", "what flew"), ("", "where"),
                ("The Orange bird rested nearby.", "what rested")]
    results = list(model.predict_candidates(requests, batch_size=2))
    assert len(results) == 3
    assert all(value == "" for value in results[1].values())
    assert all(value and value in requests[i][0] for i in (0, 2) for value in results[i].values())

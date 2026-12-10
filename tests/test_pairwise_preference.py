import numpy as np
import pytest

from studio.pairwise_preference import PreferencePair, SWAPPED_CLASSES, pair_features, symmetrized
from studio.pair_text_embeddings import embedding_comparison


def test_swapping_answers_moves_the_feature_views_without_changing_the_prompt():
    pair = PreferencePair(("Write a short plan.",), ("Sure! 1. Plan", "Done"),
                          ("# Plan\n- Consider alternatives.\n- Verify assumptions.",))
    numeric, _ = pair_features([pair, pair.swapped()], lexical=False)
    np.testing.assert_array_equal(numeric[0], numeric[1][::-1])
    assert pair.swapped().swapped() == pair


def test_probability_average_preserves_ties_and_reverses_both_win_probabilities():
    first = np.array([[.10, .55, .35], [.15, .25, .60]])
    reverse = np.array([[.40, .35, .25], [.45, .30, .25]])
    probabilities = symmetrized(first, reverse)
    np.testing.assert_array_equal(symmetrized(reverse, first)[:, SWAPPED_CLASSES], probabilities)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
    np.testing.assert_allclose(probabilities[:, 2], [.30, .425])


def test_sparse_view_is_consistent_for_swaps_and_unbalanced_turn_counts():
    pytest.importorskip("sklearn")
    pair = PreferencePair(("Where should we begin?", "One idea only."), ("Start with the data.",),
                          ("Start with a benchmark.", "Then compare."))
    _, lexical = pair_features([pair, pair.swapped()])
    assert (lexical[0] != lexical[1][::-1]).nnz == 0


def test_embedding_interactions_keep_the_same_order_convention():
    answers = (np.array([[.1, .2]]), np.array([[.2, .5]]))
    style = (np.array([[5., 8.]]), np.array([[8., 5.]]))
    original = embedding_comparison(answers, style)
    reversed_pair = embedding_comparison(answers[::-1], style[::-1])
    np.testing.assert_array_equal(original[0], reversed_pair[1])
    np.testing.assert_array_equal(original[1], reversed_pair[0])

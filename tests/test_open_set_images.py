import numpy as np

from studio.open_set_images import ImageGallery, fit_open_set, insert_unknown, validation_indices


def test_gallery_shares_labels_across_references_and_orders_distinct_identities():
    gallery = ImageGallery(np.array([[1, 0], [.99, .1], [0, 1], [-1, 0]]), ["a", "a", "b", "c"])
    ranks, scores = gallery.rank(np.array([[1, 0]]), "nearest")
    assert ranks.tolist() == [["a", "b", "c"]]
    assert insert_unknown(ranks, scores, .3, "unknown", 4) == [["a", "unknown", "b", "c"]]


def test_validation_withholds_whole_identities_as_unknown_and_known_rows_from_gallery():
    labels = np.repeat(["a", "b", "c", "d", "unknown"], 5)
    gallery, known, novel = validation_indices(labels, "unknown", 13)
    assert set(gallery).isdisjoint(known) and set(gallery).isdisjoint(novel)
    assert set(labels[gallery]).isdisjoint(labels[novel])
    assert set(labels[known]).issubset(labels[gallery])
    assert "unknown" not in labels[gallery]


def test_method_and_threshold_are_selected_without_using_prediction_rows():
    embedding = np.repeat(np.eye(6), 4, axis=0)
    labels = np.repeat(["a", "b", "c", "d", "e", "unknown"], 4)
    original = fit_open_set(embedding, labels, np.eye(6)[:2], unknown="unknown")
    changed = fit_open_set(embedding, labels, np.eye(6)[-2:], unknown="unknown")
    assert original["candidate_validation"] == changed["candidate_validation"]
    assert original["threshold"] == changed["threshold"]
    assert len(set(changed["predictions"][-1])) == 5

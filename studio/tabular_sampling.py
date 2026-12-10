"""Read a deterministic uniform sample from a CSV with bounded working memory."""

import numpy as np


def sample_csv(path, *, rows, sample_size, usecols=None, dtype=None, seed=42, chunksize=250_000):
    """Sample without replacement across all rows and verify the source row count."""
    import pandas as pd

    if not 1 <= sample_size <= rows or chunksize < 1:
        raise ValueError("Require a positive chunk size and 1 <= sample size <= row count")
    chosen = np.random.default_rng(seed).choice(rows, sample_size, replace=False, shuffle=False)
    chosen.sort()
    batches = []
    seen = 0
    selection_start = 0
    with pd.read_csv(path, chunksize=chunksize, usecols=usecols, dtype=dtype) as reader:
        for chunk in reader:
            selection_end = chosen.searchsorted(seen + len(chunk))
            if selection_end > selection_start:
                batches.append(chunk.iloc[chosen[selection_start:selection_end] - seen])
            selection_start = selection_end
            seen += len(chunk)
    if seen != rows or selection_start != sample_size:
        raise ValueError(f"Expected {rows} CSV rows, read {seen}")
    return pd.concat(batches, ignore_index=True)

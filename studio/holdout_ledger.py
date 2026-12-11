"""Sealed-test-partition consultation ledger (holdout-access metering).

Every scoring of the sealed test partition is a *consultation* of evidence
that must stay untouched until the final report. The ledger counts them with
reason tags — "test_consultations: N" as pure evidence, zero configuration:

* ``train_final_scoring`` — the one legitimate final scoring per training run;
* ``verify_replay`` — deterministic re-derivation of recorded numbers;
* ``monitor_rescore`` — rescoring a later lake version against the pinned run.

Verification and monitoring consults are legitimate on their own; only a
growing ``train_final_scoring`` count for one manifest means models were
fitted again after earlier test scores were visible (selection-after-score),
and only that pattern deserves a caution. The ledger is a plain SQLite table
keyed by manifest hash: no timestamps, no randomness — replaying the same
event sequence reproduces the same counts. The default location follows the
Studio config convention (``AGENTML_CONFIG_DIR`` or ``~/.agentml``); pass
``path=`` to keep tests hermetic.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

#: Consultation reason tags (part of the stable report surface; sorted by callers).
TRAIN_FINAL_SCORING = "train_final_scoring"
VERIFY_REPLAY = "verify_replay"
MONITOR_RESCORE = "monitor_rescore"

_TABLE = "holdout_consultations"


def _ledger_path(path: str | Path | None) -> Path:
    """Explicit path > ``AGENTML_CONFIG_DIR`` > ``~/.agentml`` (token-store convention)."""
    if path is not None:
        return Path(path)
    root = Path(os.environ.get("AGENTML_CONFIG_DIR") or Path.home() / ".agentml")
    return root / "holdout_ledger.sqlite"


def record_consultation(manifest_hash: str, reason: str, *, path: str | Path | None = None) -> int:
    """Append one consultation row and return the manifest's new total count."""
    location = _ledger_path(path)
    location.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(location)
    try:
        db.execute(
            f"CREATE TABLE IF NOT EXISTS {_TABLE} "
            "(manifest_hash TEXT NOT NULL, reason TEXT NOT NULL)"
        )
        db.execute(
            f"INSERT INTO {_TABLE} (manifest_hash, reason) VALUES (?, ?)",
            (manifest_hash, reason),
        )
        row = db.execute(
            f"SELECT COUNT(*) FROM {_TABLE} WHERE manifest_hash = ?", (manifest_hash,)
        ).fetchone()
        db.commit()
    finally:
        db.close()
    return int(row[0])


def consultation_count(manifest_hash: str, *, path: str | Path | None = None) -> int:
    """Number of sealed-test consultations recorded for a manifest hash."""
    location = _ledger_path(path)
    if not location.exists():
        return 0
    db = sqlite3.connect(location)
    try:
        row = db.execute(
            f"SELECT COUNT(*) FROM {_TABLE} WHERE manifest_hash = ?", (manifest_hash,)
        ).fetchone()
    finally:
        db.close()
    return int(row[0])


def consultation_reasons(manifest_hash: str, *, path: str | Path | None = None) -> dict[str, int]:
    """Sorted ``reason -> count`` breakdown for a manifest (the audit surface)."""
    location = _ledger_path(path)
    if not location.exists():
        return {}
    db = sqlite3.connect(location)
    try:
        rows = db.execute(
            f"SELECT reason, COUNT(*) FROM {_TABLE} WHERE manifest_hash = ? "
            "GROUP BY reason ORDER BY reason",
            (manifest_hash,),
        ).fetchall()
    finally:
        db.close()
    return {reason: int(count) for reason, count in rows}

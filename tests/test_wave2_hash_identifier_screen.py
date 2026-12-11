"""Wave 2 health batch — Item 3: the hash-shaped identifier column screen.

Evidence anchor (R4 security-engineer review, item 4; Report 16 F7
[VERIFIED]): the Kaggle PetFinder winning team hashed scraped target labels
into an innocuous external dataset's ID column (hex digests) and decoded them
in obfuscated code. Nothing content-fingerprinted that shape: ingest-root
confinement says WHICH files may enter, lineage says WHERE they came from,
but a hex-digest ID column sails through as an ordinary ``identifier``.

The screen (core_stat_hash_shaped_identifier_columns, WARNING severity,
never blocking) fires on the VALUE signature of an identifier-role column:
~100% unique, fixed-length, pure hex (or padded base64) WITHOUT separators -
the standard digest serialisations (32/40/64/128 hex chars; 24/28/44/88
padded-base64 chars). Explicit NON-targets are regression-tested: dashed
UUIDs, Snowflake-style decimal ids, repeated categorical codes, short
alphanumeric voucher codes, and non-unique hash encodings. The 108 seeded
ablation clean controls (tests/test_harness_ablation.py corpus) are also run
directly: the detector must stay silent on all of them (0% FPR).
"""

from __future__ import annotations

import base64
import hashlib
import random
import uuid
from typing import Any

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import (
    compute_sota_statistical_findings,
    detect_hash_shaped_identifier_columns,
)


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


def _petfinder_replay_rows(n: int = 60) -> list[dict[str, Any]]:
    """The PetFinder mechanics: per-row digests that decode to the label.

    Each auxiliary-file ID is md5('<row salt>:<label>') - unique per row
    (the ~100% unique signature) yet brute-force decodable to the answer, the
    shape that rode through ingest as an innocent identifier."""
    rows: list[dict[str, Any]] = []
    rng = random.Random("petfinder")
    for i in range(n):
        label = i % 3
        rows.append(
            {
                "pet_id": hashlib.md5(f"pet-{i}:{label}".encode()).hexdigest(),
                "cuteness": round(rng.uniform(0.0, 1.0), 3),
                "breed": rng.choice(["tabby", "shorthair", "ragdoll"]),
                "label": label,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# The signature fires - naming the column, explaining the case
# ---------------------------------------------------------------------------

def test_petfinder_hex_digest_id_column_fires_warning_naming_column() -> None:
    rows = _petfinder_replay_rows()
    profile = profile_tabular_data("petfinder_aux", rows, metadata={"target_column": "label"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_hash_shaped_identifier_columns"]

    assert finding.severity == "warning"  # never blocking
    assert finding.affected_columns == ["pet_id"]
    record = finding.metric_value["columns"][0]
    assert record["column"] == "pet_id"
    assert record["encoding"] == "hex"
    assert record["digest_length"] == 32
    assert record["unique_share"] == 1.0
    assert record["rows"] == 60
    # The text explains the PetFinder case...
    assert "PetFinder" in finding.interpretation
    assert "pet_id" in finding.interpretation
    assert "32-character hex" in finding.interpretation
    # ...and advises provenance checking of external files.
    assert "provenance" in finding.recommended_action
    assert "external" in finding.recommended_action
    assert "never blocking" in finding.recommended_action or "WARNING" in finding.recommended_action
    assert finding.metric_value["screen_basis"].startswith("value signature")


def test_sha256_digest_column_fires_despite_profiler_text_dtype() -> None:
    """A 64-char digest is re-typed as `text` by the profiler's 45-char
    narrative cutoff - the exact sails-through gap this screen closes."""
    rows = [
        {
            "doc_sha": hashlib.sha256(f"doc-{i}".encode()).hexdigest(),
            "label": i % 3,
        }
        for i in range(40)
    ]
    profile = profile_tabular_data("sha_probe", rows, metadata={"target_column": "label"})
    assert profile.get_column("doc_sha").dtype == "text"  # the blind spot, documented
    records = detect_hash_shaped_identifier_columns(profile, rows)
    assert [r["column"] for r in records] == ["doc_sha"]
    assert records[0]["encoding"] == "hex" and records[0]["digest_length"] == 64
    assert "doc_sha" in _findings_by_id(profile, rows)[
        "core_stat_hash_shaped_identifier_columns"
    ].affected_columns


def test_base64_padded_digest_column_fires() -> None:
    """base64.b64encode(md5(...).digest()) - 24 chars ending '==' - fires."""
    rows = [
        {
            "image_id": base64.b64encode(hashlib.md5(str(i).encode()).digest()).decode(),
            "label": i % 3,
        }
        for i in range(40)
    ]
    profile = profile_tabular_data("b64_probe", rows, metadata={"target_column": "label"})
    records = detect_hash_shaped_identifier_columns(profile, rows)
    assert [r["column"] for r in records] == ["image_id"]
    assert records[0]["encoding"] == "base64" and records[0]["digest_length"] == 24
    assert "core_stat_hash_shaped_identifier_columns" in _findings_by_id(profile, rows)


def test_undashed_uuid_hex_fires_and_dashed_uuid_is_the_legitimate_form() -> None:
    """uuid4().hex (32 chars, no separators) is byte-for-byte indistinguishable
    from an md5 digest, so it fires; the DASHED uuid stays silent (the
    legitimate serialisation carries its structure openly)."""
    n = 40
    undashed = [{"row_uuid": uuid.uuid4().hex, "label": i % 3} for i in range(n)]
    profile_u = profile_tabular_data("uuid_hex_probe", undashed, metadata={"target_column": "label"})
    assert [r["column"] for r in detect_hash_shaped_identifier_columns(profile_u, undashed)] == ["row_uuid"]

    dashed = [{"row_uuid": str(uuid.uuid4()), "label": i % 3} for i in range(n)]
    profile_d = profile_tabular_data("uuid_dash_probe", dashed, metadata={"target_column": "label"})
    assert detect_hash_shaped_identifier_columns(profile_d, dashed) == []
    assert "core_stat_hash_shaped_identifier_columns" not in _findings_by_id(profile_d, dashed)


# ---------------------------------------------------------------------------
# Explicit non-targets: the legitimate id serialisations stay silent
# ---------------------------------------------------------------------------

def _control_rows(n: int = 60) -> list[dict[str, Any]]:
    """One table of every legitimate id shape: dashed UUIDs, Snowflake-style
    decimal ids, 32-DIGIT decimal record ids (pure digits are hex-charset),
    repeated categorical codes, short alphanumeric voucher codes."""
    rng = random.Random("id_controls")
    return [
        {
            "session_uuid": str(uuid.UUID(int=rng.randrange(1 << 128))),
            "event_uuid_dashed": str(uuid.uuid4()),
            "snowflake_id": 7300000000000000 + i,
            "record_id": 10**31 + 7 * i,  # 32-digit pure-decimal id
            "order_code": rng.choice(["A101", "B202", "C303", "D404"]),
            "voucher_code": "".join(rng.choice("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8)),
            "label": i % 3,
        }
        for i in range(n)
    ]


def test_legitimate_id_serialisations_stay_silent() -> None:
    rows = _control_rows()
    profile = profile_tabular_data("id_controls", rows, metadata={"target_column": "label"})
    assert detect_hash_shaped_identifier_columns(profile, rows) == []
    assert "core_stat_hash_shaped_identifier_columns" not in _findings_by_id(profile, rows)


def test_non_unique_hash_encoding_stays_silent() -> None:
    """md5(<label>) repeated across rows is NOT ~100% unique: an entity/code
    column (three distinct digests over 60 rows), not the per-row signature."""
    rows = [
        {
            "code_digest": hashlib.md5(str(i % 3).encode()).hexdigest(),
            "label": i % 3,
        }
        for i in range(60)
    ]
    profile = profile_tabular_data("nonunique_digest", rows, metadata={"target_column": "label"})
    assert detect_hash_shaped_identifier_columns(profile, rows) == []
    assert "core_stat_hash_shaped_identifier_columns" not in _findings_by_id(profile, rows)


def test_resolved_target_column_is_never_screened() -> None:
    rows = [
        {"row_key": hashlib.md5(f"row-{i}".encode()).hexdigest(), "outcome_hash": hashlib.md5(str(i % 2).encode()).hexdigest()}
        for i in range(40)
    ]
    profile = profile_tabular_data("target_digest", rows, metadata={"target_column": "outcome_hash"})
    records = detect_hash_shaped_identifier_columns(profile, rows)
    assert [r["column"] for r in records] == ["row_key"]  # the non-target digest still fires


# ---------------------------------------------------------------------------
# Determinism + the 108 seeded ablation clean controls stay silent (0% FPR)
# ---------------------------------------------------------------------------

def test_detection_is_deterministic_and_sorted() -> None:
    rows = _petfinder_replay_rows()
    profile = profile_tabular_data("det_probe", rows, metadata={"target_column": "label"})
    first = detect_hash_shaped_identifier_columns(profile, rows)
    second = detect_hash_shaped_identifier_columns(profile, rows)
    assert first == second
    assert first == sorted(first, key=lambda rec: rec["column"])


def test_ablation_corpus_clean_controls_stay_silent() -> None:
    """The 108 seeded clean controls (18 flaw types x 6 seeds) of the planted-
    flaw corpus: the screen must not fire on ANY of them (0% FPR), nor on the
    108 flawed variants (their planted flaws are leakage/duplication/sentinel
    shapes, not digest smuggling). The corpus ids are PAT-####/decimal-style,
    never fixed-length pure-hex."""
    from tests.test_harness_ablation import SEEDS, build_ablation_corpus

    corpus = build_ablation_corpus(SEEDS)
    clean = [v for v in corpus if not v.is_flawed]
    assert len(clean) == 108
    fired_clean = fired_flawed = 0
    for variant in corpus:
        profile = profile_tabular_data(variant.variant_id, variant.rows)
        records = detect_hash_shaped_identifier_columns(profile, variant.rows)
        if records:
            if variant.is_flawed:
                fired_flawed += 1
            else:
                fired_clean += 1
    assert fired_clean == 0
    assert fired_flawed == 0

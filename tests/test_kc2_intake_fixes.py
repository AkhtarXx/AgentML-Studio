"""KC2 intake/UX fix batch — the measured problems from the tool's HOME dataset.

All citations: docs/research/2026-practitioner-research/kaggle-reality-check/
KC2_give_me_some_credit.md (Give Me Some Credit, the 2011 Kaggle competition
the banking harness calls its home dataset).

* §3.4 — the raw canonical cs-training.csv could NOT be split: its unnamed
  first header cell (the exported row index) made rows carry an empty-string
  column name, `prep split` failed with "Split source requires row objects
  with nonempty string column names", drop_columns refused empty names and
  rename_column refused an empty old_name — the tool could not self-repair
  the exact file Kaggle distributes. Fix under test: unnamed header cells are
  auto-named at ingest (deterministic names, data bytes unchanged, rename
  recorded in lineage + the ingest-scan sidecar + profile metadata).
* §3.3 — BNK-FIND-07's numeric sentinel finding was NOT auto-wired into prep
  suggestions even though its own recommended_action says "Map sentinel codes
  to NaN ..."; only CORE *string*-sentinel findings were wired. Fix under
  test: numeric sentinel semantics (the CORE numeric screen AND domain
  findings whose recommended_action names sentinel mapping) produce
  sentinel_to_null suggestions with the DETECTED values pre-filled — exactly
  the {"sentinals": [96, 98], "columns": [3 delinquency columns]} KC2 applied
  by hand.
* §3.3 — the profiler tagged five low-cardinality GMSC count columns
  (NumberOfTime30-59DaysPastDueNotWorse & family) 'identifier' via the bare
  'number' token, so prep suggest proposed grouping the split by a
  DELINQUENCY COLUMN. Fix under test: the identifier tag requires
  identifier-shaped data (>= 90% distinct) once a column carries >= 20
  values; legit identifiers (Ames `Id`, clinical `patient_id`) keep the tag.
"""
from __future__ import annotations

import csv
from pathlib import Path

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.training_split import build_split_manifest
from studio.datalake import DataLake
from studio.prep_session import PrepSession

GMSC_COLUMNS = (
    "",  # the unnamed row index — the canonical file's first header cell
    "SeriousDlqin2yrs",
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
)
GMSC_SENTINEL_COLUMNS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]


def _gmsc_rows(n: int = 200) -> list[dict[str, object]]:
    """Deterministic mini-GMSC: the documented 96/98 sentinel family planted in
    the three delinquency-count columns (KC2 phase 2: 264 rows with 98 and 5
    rows with 96 per column), unnamed first column mirroring the raw file."""
    rows: list[dict[str, object]] = []
    for i in range(n):
        rows.append(
            {
                "": i,
                "SeriousDlqin2yrs": 1 if i % 20 == 0 else 0,
                "RevolvingUtilizationOfUnsecuredLines": (i % 90) / 100.0,
                "age": 21 + (i % 40),
                # 96/98 sentinels: rows 0-2 carry 98, rows 3-4 carry 96.
                "NumberOfTime30-59DaysPastDueNotWorse": 98 if i < 3 else (96 if i < 5 else i % 11),
                "NumberOfTimes90DaysLate": 98 if i < 3 else (96 if i == 3 else i % 9),
                "NumberRealEstateLoansOrLines": i % 5,
                "NumberOfTime60-89DaysPastDueNotWorse": 98 if i < 3 else (96 if i == 4 else i % 8),
                "NumberOfDependents": i % 6,
                "MonthlyIncome": 2000.0 + (i % 50) * 37.0,
                "NumberOfOpenCreditLinesAndLoans": i % 13,
            }
        )
    return rows


def _write_gmsc_csv(path: Path, n: int = 200) -> Path:
    rows = _gmsc_rows(n)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(GMSC_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


# --------------------------------------------------------------------- fix 1 (KC2 §3.4)


def test_raw_gmsc_style_csv_ingests_and_splits_with_no_external_fix(tmp_path: Path) -> None:
    """KC2 §3.4 acceptance: the RAW file (unnamed first header cell) ingests
    AND splits with no external header fix; the auto-name is recorded as a
    finding (ingest scan + profile metadata + lineage) and the data survives."""
    lake = DataLake(tmp_path)
    source = _write_gmsc_csv(tmp_path / "cs-training.csv")
    handle = lake.register_file("gmsc_raw", source, target="SeriousDlqin2yrs")

    # The stored version has a real name where the raw file had an empty cell.
    profile = lake.get_profile("gmsc_raw")
    assert [column.name for column in profile.columns][0] == "row_id"
    assert "" not in [column.name for column in profile.columns]
    assert handle.row_count == 200 and handle.column_count == len(GMSC_COLUMNS)

    # The explicit finding: ingest-scan sidecar + profile metadata.
    scan = lake.ingest_scan("gmsc_raw")
    assert scan is not None
    finding = scan.get("auto_named_columns") or {}
    assert finding.get("finding_id") == "ingest_unnamed_columns_auto_named"
    assert finding.get("metric_value") == {"columns": [{"position": 1, "name": "row_id"}]}
    assert finding.get("affected_columns") == ["row_id"]
    assert "unnamed column at position 1 auto-named 'row_id'" in finding.get("details")
    assert (profile.metadata or {}).get("lake_auto_named_columns") == [
        {"position": 1, "name": "row_id"}
    ]

    # The rename is recorded in lineage (KC2 §3.4: "the rename is recorded in
    # lineage") — data bytes unchanged, so the entry produces no new version
    # and carries no content hashes (version attribution stays action-only).
    entries = lake.get_lineage("gmsc_raw")
    assert [entry.action_id for entry in entries] == ["ingest_auto_name_columns"]
    entry = entries[0]
    assert entry.params["renames"] == [{"position": 1, "name": "row_id"}]
    assert entry.columns_before[0] == "" and entry.columns_after[0] == "row_id"
    assert entry.rows_before == entry.rows_after == 200
    assert entry.content_hash_in == "" and entry.content_hash_out == ""
    assert "rename" in entry.emitted_code

    # The data bytes are unchanged: the row-index values moved under row_id.
    rows = lake.get_snapshot_rows("gmsc_raw", 1)
    assert rows[0]["row_id"] == "0" and rows[199]["row_id"] == "199"
    assert rows[0]["SeriousDlqin2yrs"] == "1"

    # KC2 §3.4's exact blocker is gone: the RAW file splits with no fix.
    manifest = build_split_manifest(
        "gmsc_raw", 1, rows, target="SeriousDlqin2yrs", test_fraction=0.25, seed=0
    )
    assert manifest.row_count == 200
    assert manifest.columns[0] == "row_id"
    assert len(manifest.train_indices) + len(manifest.test_indices) == 200


def test_auto_name_is_deterministic_collision_safe_and_handles_blank_variants(
    tmp_path: Path,
) -> None:
    """Auto-names are stable across ingests, unique against existing column
    names (row_id collision -> row_id_2), and cover whitespace-only/BOM-only
    cells; a plain named header records nothing."""
    lake = DataLake(tmp_path)
    source = tmp_path / "header_variants.csv"
    source.write_text(
        ",row_id, ,a\n" "1,7,9,x\n" "2,8,10,y\n",
        encoding="utf-8",
    )
    handle = lake.register_file("variants", source)
    assert [column.name for column in lake.get_profile("variants").columns] == [
        "row_id_2",
        "row_id",
        "column_3",
        "a",
    ]
    assert handle.column_count == 4

    # Determinism: the same file registered under a second name gets identical
    # auto-names (position-derived, no clock or randomness).
    again = DataLake(tmp_path / "second_lake")
    again.register_file("variants", source)
    assert [
        column.name for column in again.get_profile("variants").columns
    ] == ["row_id_2", "row_id", "column_3", "a"]

    # BOM-only and whitespace-only cells are unnamed too; every surviving
    # column keeps its data.
    bom = tmp_path / "bom_only.csv"
    bom.write_text("\ufeff,b,\n5,1,z\n6,2,w\n", encoding="utf-8")
    lake.register_file("bom", bom)
    assert [column.name for column in lake.get_profile("bom").columns] == [
        "row_id",
        "b",
        "column_3",
    ]
    rows = lake.get_snapshot_rows("bom", 1)
    assert rows[0]["row_id"] == "5" and rows[1]["column_3"] == "w"

    # A fully named header records no auto-name artifacts at all.
    plain = tmp_path / "plain.csv"
    plain.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    lake.register_file("plain", plain)
    assert "lake_auto_named_columns" not in (lake.get_profile("plain").metadata or {})
    assert lake.get_lineage("plain") == []
    assert not ((lake.ingest_scan("plain") or {}).get("auto_named_columns"))


def test_auto_name_surfaces_in_ingest_output_and_dictionary(tmp_path, capsys) -> None:
    """The CLI ingest output carries the explicit note; the dictionary
    documents the auto-named column in place."""
    from studio import cli

    lake_root = tmp_path / "lake"
    source = _write_gmsc_csv(tmp_path / "cs-training.csv", n=40)
    code = cli.main(
        ["--root", str(lake_root), "ingest", "--name", "gmsc_note", "--file", str(source),
         "--target", "SeriousDlqin2yrs"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "note: unnamed column at position 1 auto-named 'row_id'" in out

    lake = DataLake(lake_root)
    dictionary = lake.dictionary("gmsc_note")
    row_id_entry = next(e for e in dictionary.columns if e.name == "row_id")
    assert "AUTO-NAMED AT INGEST" in (row_id_entry.domain_note or "")


# --------------------------------------------------------------------- fix 3 (KC2 §3.3, profiler)


def test_gmsc_count_columns_lose_the_identifier_tag_legit_identifiers_keep_it() -> None:
    """KC2 §3.3: the five low-cardinality count columns (>= 20 rows of data,
    ~5-15 distinct counts) never take the 'identifier' tag; genuinely
    identifier-shaped columns (Ames `Id`, clinical `patient_id`, a unique
    surrogate) still do."""
    rows = [
        {
            "Id": i,                                   # Ames-style unique id
            "patient_id": f"PAT-{i:04d}",             # clinical-style unique id
            "NumberOfTime30-59DaysPastDueNotWorse": i % 11,
            "NumberOfTimes90DaysLate": i % 9,
            "NumberRealEstateLoansOrLines": i % 5,
            "NumberOfTime60-89DaysPastDueNotWorse": i % 8,
            "NumberOfDependents": i % 6,
            "age": 21 + (i % 40),
        }
        for i in range(200)
    ]
    profile = profile_tabular_data("gmsc_probe", rows)
    for column in (
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberRealEstateLoansOrLines",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfDependents",
    ):
        tags = profile.get_column(column).semantic_tags
        assert "identifier" not in tags, f"{column} must not be tagged identifier (KC2 3.3)"
    for column in ("Id", "patient_id"):
        assert "identifier" in profile.get_column(column).semantic_tags


def test_identifier_shape_rule_small_n_and_empty_columns_keep_name_evidence() -> None:
    """Below _IDENTIFIER_SHAPE_MIN_ROWS the data cannot testify about shape,
    so the name-only tag stands: the 2-row duplicated customer_id (the pk-
    duplicate fixture regime) and an all-null id-named column stay tagged."""
    rows = [{"customer_id": "a", "note": "same"}, {"customer_id": "a", "note": "same"}]
    profile = profile_tabular_data("tiny", rows)
    assert "identifier" in profile.get_column("customer_id").semantic_tags

    empty = [{"order_id": None, "amount": 1.0}] * 25
    profile = profile_tabular_data("empty_id", empty)
    assert "identifier" in profile.get_column("order_id").semantic_tags


# --------------------------------------------------------------------- fix 2 (KC2 §3.3, wiring)


def _sentinel_suggestion(suggestions: list[dict]) -> dict | None:
    return next(
        (s for s in suggestions if s.get("action_id") == "sentinel_to_null"), None
    )


def test_prep_suggest_wires_bnk_find07_into_sentinel_to_null_for_gmsc(tmp_path: Path) -> None:
    """KC2 §3.3+§3.6 acceptance, real flow: `prep suggest` on a GMSC-shaped
    dataset proposes sentinel_to_null for the three delinquency columns with
    [96, 98] pre-filled (BNK-FIND-07 detected them by name), the suggestion
    applies first try, and the count columns never appear in a group-split
    suggestion."""
    lake = DataLake(tmp_path)
    source = _write_gmsc_csv(tmp_path / "cs-training.csv")
    lake.register_file("gmsc", source, target="SeriousDlqin2yrs")
    session = PrepSession(lake)

    suggestions = session.suggest("gmsc", limit=50)
    sentinel = _sentinel_suggestion(suggestions)
    assert sentinel is not None, "BNK-FIND-07 must be wired into a sentinel_to_null suggestion"
    assert sentinel["params"] == {"sentinals": [96, 98], "columns": GMSC_SENTINEL_COLUMNS}
    assert "BNK-FIND-07" in sentinel["reason"]
    assert "[96, 98]" in sentinel["reason"]

    # KC2 §3.3's misfire is gone: no group-split suggestion proposes grouping
    # by a delinquency/count column (the profiler no longer tags them).
    splits = [s for s in suggestions if s.get("action_id") == "split_train_test"]
    for suggestion in splits:
        group = (suggestion.get("params") or {}).get("group_column")
        assert group not in GMSC_SENTINEL_COLUMNS

    # Applying the suggested params works first try (KC2 §3.6, by hand then).
    result = session.apply("gmsc", "sentinel_to_null", sentinel["params"])
    assert result.blocked is False, result.blocked_reason
    assert result.new_version == 2
    cleaned = lake.get_rows("gmsc", version=2)
    for column in GMSC_SENTINEL_COLUMNS:
        values = {row[column] for row in cleaned}
        assert values.isdisjoint({96, 98}), f"{column} still carries 96/98 after the apply"

    # And the suggestion does not re-propose on the cleaned version (KC2 §3.6:
    # re-harness verified the fix — the 96/98 entries are gone).
    assert _sentinel_suggestion(session.suggest("gmsc", limit=50)) is None


def test_numeric_sentinel_wiring_recovers_values_the_sample_missed(tmp_path, monkeypatch) -> None:
    """The DETECTED sentinel values come from the full stored version, not the
    finding's row sample: KC2 §3.1's issue string showed values=[98.0] (the
    10,000-row sample missed the five rows holding 96) — the suggestion must
    still pre-fill [96, 98]. Non-sentinel issue kinds (extreme utilization)
    never map to sentinel_to_null."""
    lake = DataLake(tmp_path)
    source = _write_gmsc_csv(tmp_path / "cs-training.csv")
    lake.register_file("gmsc", source, target="SeriousDlqin2yrs")

    # The harness snapshot the finding's sample would have produced: the
    # issue strings show only [98.0] (sample truncation), plus a non-sentinel
    # RUOL entry exactly like KC2 §3.1.
    crafted = {
        "findings": [
            {
                "finding_id": "BNK-FIND-07",
                "severity": "warning",
                "metric_name": "impossible_or_sentinel_columns",
                "metric_value": {
                    "columns": ["RevolvingUtilizationOfUnsecuredLines", *GMSC_SENTINEL_COLUMNS],
                    "issues": [
                        "RevolvingUtilizationOfUnsecuredLines: extreme utilization > 150% values=[3538.0]",
                        "NumberOfTime30-59DaysPastDueNotWorse: delinquency-count sentinel >= 90 (96/98) values=[98.0]",
                        "NumberOfTimes90DaysLate: GMSC 96/98 sentinel pair both present on past-due/delinquency counts values=[98.0]",
                        "NumberOfTime60-89DaysPastDueNotWorse: delinquency-count sentinel >= 90 (96/98) values=[98.0]",
                    ],
                },
                "recommended_action": (
                    "Map sentinel codes to NaN with explicit `_is_sentinel` / thin-file "
                    "indicator flags ... before any model training."
                ),
            }
        ],
        "gates": [],
        "primary_harness": {},
    }
    monkeypatch.setattr(lake, "run_harness", lambda name, **kwargs: crafted)
    suggestions = PrepSession(lake).suggest("gmsc", limit=50)
    sentinel = _sentinel_suggestion(suggestions)
    assert sentinel is not None
    # All three columns share {96, 98} on the stored version -> ONE suggestion,
    # exactly the params KC2 applied manually; RUOL is not dragged in.
    assert sentinel["params"] == {"sentinals": [96, 98], "columns": GMSC_SENTINEL_COLUMNS}
    assert "finding BNK-FIND-07" in sentinel["reason"]


def test_core_numeric_sentinel_screen_wires_dominant_values(tmp_path, monkeypatch) -> None:
    """The CORE numeric sentinel screen (999.99-style defaults) produces
    sentinel_to_null suggestions too; columns sharing the dominant value merge
    and the target column is never proposed."""
    lake = DataLake(tmp_path)
    lake.register_rows(
        "hpsa",
        [
            {"hpsa_score": 999.99 if i % 3 == 0 else 4.0 + i, "air_hpsa": 999.99 if i % 4 == 0 else 2.0, "target": i % 2}
            for i in range(60)
        ],
        target="target",
    )
    crafted = {
        "findings": [
            {
                "finding_id": "core_stat_sentinel_numeric_columns",
                "severity": "warning",
                "metric_name": "sentinel_numeric_share",
                "metric_value": {
                    "columns": [
                        {"column": "hpsa_score", "value": 999.99, "share": 0.4, "rows": 60, "evidence": "continuous-looking stats"},
                        {"column": "air_hpsa", "value": 999.99, "share": 0.3, "rows": 60, "evidence": "continuous-looking stats"},
                        {"column": "target", "value": 1.0, "share": 0.5, "rows": 60, "evidence": "monetary-tagged"},
                    ],
                    "threshold": 0.2,
                    "worst_sentinel_ratio": 0.4,
                },
                "recommended_action": "Confirm with the data owner; recode it to an explicit null.",
            }
        ],
        "gates": [],
        "primary_harness": {},
    }
    monkeypatch.setattr(lake, "run_harness", lambda name, **kwargs: crafted)
    suggestions = PrepSession(lake).suggest("hpsa", limit=50)
    sentinel = _sentinel_suggestion(suggestions)
    assert sentinel is not None
    assert sentinel["params"] == {"sentinals": [999.99], "columns": ["hpsa_score", "air_hpsa"]}
    assert "core_stat_sentinel_numeric_columns" in sentinel["reason"]

"""Wave 10 batch B, fix 1 — prep-apply idempotency keyed on (action, apply).

The w5-ts latent bug, measured in the field (the agent's own ladder state
log + recovery patch, worktree ``w5-ts``/colab):

The w5-ts field run (web-traffic panel ladder) emitted a prep chain of
``datetime_parts`` plus FOUR ``grouped_rolling_stats`` applies sharing ONE
action id (windows 7/28/8-by-dayofweek/365, stats mean / median+std / mean /
mean, output names gr7/gr28/grdow8/gr365). A connection-flake kernel
interrupt struck after the gr7 apply had completed and saved its version,
and the resumer — whose idempotency check keyed on the ACTION ID ALONE —
could not distinguish the four applies: a resumed chain could skip the
wrong apply or re-apply one twice. The agent had to hand-write a synthetic
recovery record into its state log (``w5ts_patch_state.py``: "the hardened
prep idempotency (keyed on action_id + apply_key) picks both up") — the
failure mode of an idempotency ledger kept OUTSIDE the apply transaction.

The product fix (studio/prep_session.py): ``run_recipe(resume=True)``
keys idempotency on the ``(action_id, params)`` fingerprint — the apply
identity the w5-ts agent's hardened ``apply_key`` reached for, where the
rolling actions' ``name`` param is simply part of the hashed params — and
reads it from the guarded executor's OWN save-version lineage (the entry
is appended by the same code that saves the version, so the
lost-log-line failure mode cannot lose the record). A blocked apply (no
version saved) never counts as applied.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from studio.datalake import DataLake
from studio.prep_session import PrepSession, _apply_fingerprint


def _panel_rows(pages: int = 3, days: int = 12) -> list[dict]:
    """A web-traffic-panel shape (the w5-ts fixture's columns): one row per
    page x date with daily views. Deterministic modular arithmetic only."""
    rows: list[dict] = []
    for page in range(pages):
        for day in range(days):
            rows.append(
                {
                    "page": f"page_{page}",
                    "date": f"2024-01-{day + 1:02d}",
                    "views": 100.0 + page * 10.0 + (day * 7 % 23),
                }
            )
    return rows


#: The w5-ts prep chain verbatim in shape: one datetime_parts apply plus
#: FOUR grouped_rolling_stats applies sharing one action id — windows
#: 7/28/8-by-dayofweek/365, different stats and output names (gr7/gr28/
#: grdow8/gr365). ``expected_version`` is the version AFTER the apply in a
#: clean single pass.
W5TS_RECIPE: list[dict] = [
    {
        "action_id": "datetime_parts",
        "params": {"column": "date", "parts": ["dayofweek"]},
    },
    {
        "action_id": "grouped_rolling_stats",
        "params": {
            "entity_column": "page",
            "value_column": "views",
            "order_column": "date",
            "window": 7,
            "stats": ["mean"],
            "name": "gr7",
        },
    },
    {
        "action_id": "grouped_rolling_stats",
        "params": {
            "entity_column": "page",
            "value_column": "views",
            "order_column": "date",
            "window": 28,
            "stats": ["median", "std"],
            "name": "gr28",
        },
    },
    {
        "action_id": "grouped_rolling_stats",
        "params": {
            "entity_column": "page",
            "group_columns": ["date_dayofweek"],
            "value_column": "views",
            "order_column": "date",
            "window": 8,
            "stats": ["mean"],
            "name": "grdow8",
        },
    },
    {
        "action_id": "grouped_rolling_stats",
        "params": {
            "entity_column": "page",
            "value_column": "views",
            "order_column": "date",
            "window": 365,
            "stats": ["mean"],
            "name": "gr365",
        },
    },
]


class TestApplyFingerprint:
    def test_same_action_different_params_are_distinct_applies(self) -> None:
        """The w5-ts bug's root cause, pinned at the unit: the four rolling
        applies share ONE action id, so an action-id-only key collides — the
        (action_id, params) fingerprint must give four DISTINCT keys."""
        fingerprints = {
            _apply_fingerprint(step["action_id"], step["params"]) for step in W5TS_RECIPE[1:]
        }
        assert len(fingerprints) == 4, "the four same-action applies must be distinct applies"

    def test_fingerprint_is_canonical_param_order_independent(self) -> None:
        """Dict key order never matters: the canonical-JSON encoding sorts
        keys, so a re-sent step (params re-parsed from JSON) re-finds its
        own lineage entry."""
        first = _apply_fingerprint(
            "grouped_rolling_stats",
            {"window": 7, "stats": ["mean"], "name": "gr7", "entity_column": "page"},
        )
        second = _apply_fingerprint(
            "grouped_rolling_stats",
            {"entity_column": "page", "name": "gr7", "stats": ["mean"], "window": 7},
        )
        assert first == second

    def test_identical_apply_is_the_same_key_and_a_different_action_is_not(self) -> None:
        same = _apply_fingerprint("grouped_rolling_stats", W5TS_RECIPE[1]["params"])
        assert same == _apply_fingerprint("grouped_rolling_stats", dict(W5TS_RECIPE[1]["params"]))
        assert same != _apply_fingerprint("datetime_parts", {"column": "date"})


class TestResumeIdempotency:
    def test_interrupted_chain_resumes_exactly_once_per_apply(self, tmp_path: Path) -> None:
        """THE acceptance: the w5-ts chain (datetime_parts + four rolling
        applies), interrupted after two applies, then re-sent whole with
        resume=True — the two applied steps skip, the three pending steps
        apply EXACTLY ONCE each, and every rolling output column appears
        exactly once in the final data (no double-apply, no wrong-skip)."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("web_traffic_panel", _panel_rows())
        session = PrepSession(lake)

        # the connection drop: the chain dies after the first two applies
        # (datetime_parts + gr7 — the exact w5-ts interrupt point).
        partial = session.run_recipe("web_traffic_panel", W5TS_RECIPE[:2])
        assert len(partial) == 2
        assert all(not result.blocked for result in partial)
        assert lake.latest_version("web_traffic_panel") == 3

        # the resume: the WHOLE chain is re-sent.
        results = session.run_recipe("web_traffic_panel", W5TS_RECIPE, resume=True)
        assert len(results) == len(W5TS_RECIPE)

        skipped = [result for result in results if result.new_version is None]
        applied = [result for result in results if result.new_version is not None]
        assert len(skipped) == 2, "the two already-applied steps skip"
        assert len(applied) == 3, "the three pending steps apply exactly once each"
        assert [result.action_id for result in applied] == ["grouped_rolling_stats"] * 3
        assert [result.params["name"] for result in applied] == ["gr28", "grdow8", "gr365"]

        # ingest v1 + 2 (interrupted run) + 3 (resume) = 6 versions, and the
        # lineage recorded exactly 5 allowed applies — no re-applies.
        assert lake.latest_version("web_traffic_panel") == 6
        entries = lake.get_lineage("web_traffic_panel")
        assert [entry.action_id for entry in entries if not entry.blocked] == [
            "datetime_parts",
            "grouped_rolling_stats",
            "grouped_rolling_stats",
            "grouped_rolling_stats",
            "grouped_rolling_stats",
        ]

        # the skip is auditable: each skipped result names the ORIGINAL
        # lineage entry (not a new one) and the per-apply fingerprint.
        applied_lineage_ids = {
            entry.entry_id for entry in lake.get_lineage("web_traffic_panel")[:2]
        }
        for result in skipped:
            assert result.lineage_id in applied_lineage_ids
            assert result.rows_before == len(_panel_rows())  # mirrored from the entry
            assert any(note.startswith("resume: skipped") for note in result.notes)
            assert any("fingerprint" in note for note in result.notes)

        # every rolling output column exists EXACTLY once — the wrong-skip /
        # double-apply failure modes of the action-id-only key would leave a
        # duplicated gr column or a missing one.
        columns: dict[str, int] = {}
        for row in lake.get_rows("web_traffic_panel"):
            for key in row:
                columns[key] = columns.get(key, 0) + 1
        expected_parts = {
            "gr7": {"mean"},
            "gr28": {"median", "std"},
            "grdow8": {"mean"},
            "gr365": {"mean"},
        }
        for name, stats in expected_parts.items():
            for stat in stats:
                column = f"{name}_{stat}"
                assert column in columns, f"{column} missing — the wrong apply was skipped"
                assert columns[column] == len(_panel_rows())

    def test_genuinely_identical_reapply_dedupes(self, tmp_path: Path) -> None:
        """A completed chain re-sent with resume=True detects the dedupe:
        every step skips, nothing applies, no new versions, no new lineage."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("web_traffic_panel", _panel_rows())
        session = PrepSession(lake)
        first = session.run_recipe("web_traffic_panel", W5TS_RECIPE, resume=True)
        assert lake.latest_version("web_traffic_panel") == 6
        entries_after_first = [
            entry.entry_id for entry in lake.get_lineage("web_traffic_panel")
        ]

        again = session.run_recipe("web_traffic_panel", W5TS_RECIPE, resume=True)
        assert len(again) == len(W5TS_RECIPE)
        assert all(result.new_version is None for result in again)
        assert all(not result.blocked for result in again)
        assert all(any("resume: skipped" in note for note in result.notes) for result in again)
        assert lake.latest_version("web_traffic_panel") == 6
        assert [
            entry.entry_id for entry in lake.get_lineage("web_traffic_panel")
        ] == entries_after_first

        # and a step repeated INSIDE one recipe dedupes against the run's
        # own bookkeeping: the duplicated gr7 apply runs once.
        duplicated = [*W5TS_RECIPE, dict(W5TS_RECIPE[1])]
        third = session.run_recipe("web_traffic_panel", duplicated, resume=True)
        assert sum(1 for result in third if result.new_version is not None) == 0

    def test_resume_false_keeps_original_semantics(self, tmp_path: Path) -> None:
        """resume=False (the default) is byte-for-byte the old executor
        behavior — which on a re-sent chain means the LOUD collision: the
        derive actions refuse to overwrite existing output columns
        ("raises rather than silently overwriting"), so without the resume
        key a re-sent prep chain crashes at the first duplicate apply.
        That crash is the pre-fix status quo the w5-ts agent had to script
        around (and why its resumers existed at all); it stays unchanged."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("web_traffic_panel", _panel_rows())
        session = PrepSession(lake)
        session.run_recipe("web_traffic_panel", W5TS_RECIPE[:2])
        with pytest.raises(ValueError, match="already exist"):
            session.run_recipe("web_traffic_panel", W5TS_RECIPE)

    def test_blocked_apply_is_retried_not_skipped_on_resume(self, tmp_path: Path) -> None:
        """A blocked apply saved no version, so it NEVER counts as applied:
        resuming retries it (and it may block again — honestly reported),
        while the step after it that DID apply skips."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows(
            "blocked_chain",
            [{"pk": i, "keep": i % 2, "y": i % 2} for i in range(30)],
            target="y",
        )
        session = PrepSession(lake)
        recipe = [
            {"action_id": "drop_columns", "params": {"columns": ["keep"]}},
            # B2: dropping the resolved target column blocks (no version saved).
            {"action_id": "drop_columns", "params": {"columns": ["y"]}},
        ]
        results = session.run_recipe("blocked_chain", recipe, stop_on_blocker=False)
        assert [result.blocked for result in results] == [False, True]
        assert lake.latest_version("blocked_chain") == 2  # only the first apply saved

        resumed = session.run_recipe("blocked_chain", recipe, stop_on_blocker=False, resume=True)
        # the applied step skips; the BLOCKED step retries (and blocks again).
        assert [result.blocked for result in resumed] == [False, True]
        assert resumed[0].new_version is None
        assert "resume: skipped" in resumed[0].notes[0]
        assert resumed[1].new_version is None
        assert resumed[1].blocked_reason is not None
        assert lake.latest_version("blocked_chain") == 2  # nothing new saved

    def test_resume_step_validation_mirrors_executor_contract(self, tmp_path: Path) -> None:
        """The resume path keeps the executor's step-shape ValueError
        contract (bad steps raise before anything applies)."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("web_traffic_panel", _panel_rows())
        session = PrepSession(lake)
        with pytest.raises(ValueError, match="steps\\[1\\]"):
            session.run_recipe(
                "web_traffic_panel",
                [{"action_id": "datetime_parts", "params": {}}, {"params": {}}],
                resume=True,
            )
        with pytest.raises(ValueError, match="must be a list"):
            session.run_recipe("web_traffic_panel", "not-a-list", resume=True)  # type: ignore[arg-type]

    def test_applied_applies_reads_only_allowed_lineage(self, tmp_path: Path) -> None:
        """The public resume substrate: fingerprints come from ALLOWED
        entries only (a blocked apply never joins the map), keyed per
        (action, apply) — four distinct keys for the four rolling applies."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("web_traffic_panel", _panel_rows())
        session = PrepSession(lake)
        session.run_recipe("web_traffic_panel", W5TS_RECIPE)
        applied = session.applied_applies("web_traffic_panel")
        rolling_keys = {
            _apply_fingerprint(step["action_id"], step["params"]) for step in W5TS_RECIPE[1:]
        }
        assert rolling_keys <= set(applied)
        assert len(applied) == 5
        # each fingerprint maps to its OWN lineage entry (the per-apply tag
        # is unambiguous — the action-id-only key could not do this).
        assert len({entry.entry_id for entry in applied.values()}) == len(applied)

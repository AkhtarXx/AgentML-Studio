"""PrepSession — the guarded front door to preprocessing, plus harness-driven suggestions.

Contract (studio/CONTRACTS.md, "executor.py + prep_session.py")::

    class PrepSession(lake):
      - apply(dataset, action_id, params, force=False) -> ActionResult
      - run_recipe(dataset, steps, stop_on_blocker=True) -> list[ActionResult]
      - suggest(dataset, limit=10) -> list[{action_id, params, reason}]

BLOCK RULES (implemented once, in the guard the executor calls — the executor
never duplicates them). Unless ``force=True`` an apply is BLOCKED when:

  B1  any harness gate that PASSED in the before-run FAILS in the after-run at
      severity "blocker" (newly failing blocker gates);
  B2  the action loses the resolved target column — params target
      ``profile.metadata['resolved_target']`` (or the target alias) with a
      drop/cast/rename/select-style action and the candidate rows no longer
      carry the target column, or carry fewer than 2 distinct non-null values;
  B3  the action produces 0 rows.

Check order is B3 -> B2 -> B1 (most specific failure first) so the recorded
``blocked_reason`` names the decisive rule deterministically. A blocked apply
records its lineage with ``blocked=True`` and DOES NOT save a version;
``force=True`` overrides (blocked=False, a ``'forced: ...'`` note, and an
"overridden by force" marker in the lineage's blocked_reason).

suggest() reads the FULL harness output (findings, gate results, what_to_ignore
guidance, the stored profile's semantic tags) — not a static catalog — and
proposes the matching registered action for each signal, with every reason
citing the finding_id / gate_id / profiler tag it came from. Two Round 7
P1.4 advisories are note-only (``action_id=None``): the metric-ambiguity
advisory when >= 2 columns carry competing monetary metric tokens
(revenue/gmv/sales/turnover — ktx/LinkedIn evidence), and the coverage
advisory when the harness directive carries the Round 5 low-evidence
markers (``chk_core_low_evidence_directive`` / "LOW DOMAIN EVIDENCE" — the
question may be outside the playbook's coverage; ask for a data dictionary
instead of guessing).
"""
from __future__ import annotations

import re
from typing import Any

from libs.harness_core.profiler import parse_dirty_numeric
from studio.actions import get_action, row_count_before_after
from studio.datalake import DataLake
from studio.executor import GuardResult, PreprocessExecutor
from studio.types import ActionResult

__all__ = ["PrepSession"]

_BLOCKER_SEVERITY = "blocker"

#: what_to_ignore guidance is treated as LEAKAGE advice when its text matches
#: this (field_pattern + reason + handling + pitfalls are scanned).
_LEAKAGE_HINT_RE = re.compile(
    r"leak|post[-_ ]?(?:outcome|default|event|decision|approval|disbursal|discharge"
    r"|adjudicat)|recover|charge[-_ ]?off|write[-_ ]?off|collection|foreclosure"
    r"|settlement",
    re.IGNORECASE,
)

#: Failing gate ids that call for PII de-identification (healthcare quarantine).
_PHI_GATE_TOKENS = ("phi", "hipaa", "pii")

#: P1.4 metric-ambiguity advisory (ktx failure list L03 F15 / HN metric
#: ambiguity L03 F7): column-name tokens that each name a PLAUSIBLE monetary
#: metric definition. Two or more of them in one dataset means the metric
#: definition itself is ambiguous — the #1 text-to-SQL clarification step.
_METRIC_TOKENS = ("revenue", "gmv", "sales", "turnover")


def _distinct_non_null(rows: list[dict[str, Any]], column: str) -> int:
    """Count distinct non-null values of ``column`` across ``rows`` (unhashable-safe)."""
    seen: set[Any] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        value = row.get(column)
        if value is None:
            continue
        try:
            hash(value)
        except TypeError:
            value = repr(value)
        seen.add(value)
    return len(seen)


def _is_dirty_numeric_string(value: Any) -> bool:
    """True for strings that parse as numbers ONLY through dirty-format handling
    (currency symbols, thousands separators, accounting parentheses, percentages)
    — i.e. ``parse_dirty_numeric`` succeeds but ``float()`` does not."""
    if not isinstance(value, str):
        return False
    if parse_dirty_numeric(value) is None:
        return False
    try:
        float(value.strip())
    except ValueError:
        return True
    return False


class PrepSession:
    """Guarded preprocessing session over one :class:`~studio.datalake.DataLake`."""

    def __init__(self, lake: DataLake) -> None:
        self.lake = lake
        self.executor = PreprocessExecutor(lake, guard=self._guard)

    # ------------------------------------------------------------------ API

    def apply(
        self,
        dataset: str,
        action_id: str,
        params: dict[str, Any] | None = None,
        force: bool = False,
    ) -> ActionResult:
        """Apply one action through the guarded executor (see module docstring)."""
        return self.executor.apply(dataset, action_id, params, force=force)

    def run_recipe(
        self,
        dataset: str,
        steps: list[dict[str, Any]],
        stop_on_blocker: bool = True,
    ) -> list[ActionResult]:
        """Chain actions on one dataset; optionally stop at the first block."""
        return self.executor.run_recipe(dataset, steps, stop_on_blocker=stop_on_blocker)

    # ------------------------------------------------------------------ block rules (the guard)

    def _guard(
        self,
        dataset: str,
        action_id: str,
        params: dict[str, Any],
        context: dict[str, Any],
    ) -> GuardResult:
        """B1/B2/B3 (module docstring) + advisory notes; the executor calls this."""
        notes: list[str] = []
        new_rows = context.get("new_rows") or []
        rows_before = context.get("rows_before") or []

        # B3 — emptied dataset (checked first: the most specific failure).
        if len(new_rows) == 0:
            return True, (
                f"B3: action {action_id!r} with params {params!r} empties the dataset "
                f"(0 of {len(rows_before)} rows survive); the studio refuses to save "
                "an empty version"
            ), notes

        # B2 — resolved-target loss (params target the resolved target column and
        # the candidate rows no longer carry a usable label).
        target = self._resolved_target(context.get("profile"))
        if target is not None and target in (context.get("columns_before") or []):
            why = self._target_lost(action_id, params, target, context)
            if why is not None:
                return True, f"B2: {why}", notes

        # B1 — newly failing blocker gates.
        gate_diff = [r for r in context.get("gate_diff") or [] if isinstance(r, dict)]
        newly_failing_blockers = [
            record
            for record in gate_diff
            if record.get("after_passed") is False
            and record.get("before_passed") is True
            and str(record.get("severity") or "").lower() == _BLOCKER_SEVERITY
        ]
        if newly_failing_blockers:
            gate_ids = ", ".join(str(record.get("gate_id")) for record in newly_failing_blockers)
            return True, (
                f"B1: gate(s) {gate_ids} newly FAIL at blocker severity after "
                f"applying {action_id!r} with params {params!r} (they passed in the "
                "before-harness)"
            ), notes

        # Advisory notes (never blocking): resolved gates + soft new failures.
        resolved = [
            record
            for record in gate_diff
            if record.get("before_passed") is False and record.get("after_passed") is True
        ]
        if resolved:
            notes.append(
                "resolved gate(s): "
                + ", ".join(str(record.get("gate_id")) for record in resolved)
            )
        soft_failures = [
            record
            for record in gate_diff
            if record.get("after_passed") is False
            and record.get("before_passed") is True
            and str(record.get("severity") or "").lower() != _BLOCKER_SEVERITY
        ]
        if soft_failures:
            notes.append(
                "newly failing non-blocker gate(s): "
                + ", ".join(str(record.get("gate_id")) for record in soft_failures)
            )

        # P1.4 (Round 7, ktx failure list L03 F15): join-cardinality advisory
        # notes — a fan-out warning when a groupby key is near-unique, a
        # row-count delta when groupby/pivot reshape the grain. Advisory only
        # (never blocking); sort/sample/filter deltas are their declared
        # contract and stay silent. Attached on the ALLOWED path only: the
        # note documents an action that actually applied.
        notes.extend(
            row_count_before_after(len(rows_before), len(new_rows), action_id)
        )
        return False, None, notes

    @staticmethod
    def _resolved_target(profile: Any) -> str | None:
        """Resolved target column: ``metadata['resolved_target']`` first, then the
        explicit ``target_column`` / ``target`` aliases, then the legacy
        ``target`` semantic tag. ``hasattr``/isinstance-guarded throughout."""
        metadata = getattr(profile, "metadata", None)
        if isinstance(metadata, dict):
            for key in ("resolved_target", "target_column", "target"):
                value = metadata.get(key)
                if isinstance(value, str) and value:
                    return value
        for column in getattr(profile, "columns", None) or []:
            tags = getattr(column, "semantic_tags", None) or []
            if isinstance(tags, (list, tuple, set)) and "target" in tags:
                return getattr(column, "name", None)
        return None

    @staticmethod
    def _target_lost(
        action_id: str,
        params: dict[str, Any],
        target: str,
        context: dict[str, Any],
    ) -> str | None:
        """B2 core: did this action lose the resolved target? Returns the reason
        (truthy) when yes, None when the label survives."""
        columns_after = context.get("columns_after") or []
        if target not in columns_after:
            return (
                f"params {params!r} of action {action_id!r} target the resolved target "
                f"column {target!r} (profile.metadata['resolved_target']) and the action "
                "removes it from the dataset"
            )
        distinct = _distinct_non_null(context.get("new_rows") or [], target)
        if distinct < 2:
            return (
                f"params {params!r} of action {action_id!r} target the resolved target "
                f"column {target!r} and degenerate it: only {distinct} distinct non-null "
                "value(s) would remain"
            )
        return None

    # ------------------------------------------------------------------ suggestions

    def suggest(self, dataset: str, limit: int = 10) -> list[dict[str, Any]]:
        """Harness-driven action suggestions for the latest version of ``dataset``.

        Sources (in contract order): the core sentinel-string finding, leakage
        guidance (what_to_ignore matches + the AUROC leakage screen), the
        duplicate-rows finding, failing PHI gates, string-dated temporal columns,
        dirty numerics, group/temporal split keys, and the class-imbalance note
        (advice only — ``action_id=None``). Two P1.4 (Round 7) note-only
        advisories follow: the metric-ambiguity advisory (>= 2 competing
        monetary metric tokens among revenue/gmv/sales/turnover columns —
        ktx/LinkedIn evidence) and, finally, the coverage advisory when the
        harness directive carries the Round 5 low-evidence markers. Every
        reason cites the finding_id / gate_id / profiler tag it was derived
        from.
        """
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")

        harness = self.lake.run_harness(dataset)
        profile = self.lake.get_profile(dataset)
        findings = {
            finding.get("finding_id"): finding
            for finding in harness.get("findings") or []
            if isinstance(finding, dict) and finding.get("finding_id")
        }
        gates = [gate for gate in harness.get("gates") or [] if isinstance(gate, dict)]
        primary = harness.get("primary_harness") or {}
        to_ignore = [
            guidance
            for guidance in primary.get("what_to_ignore") or []
            if isinstance(guidance, dict)
        ]
        target = self._resolved_target(profile)
        suggestions: list[dict[str, Any]] = []

        # 1) core sentinel-string finding -> sentinel_to_null
        sentinel = findings.get("core_stat_sentinel_string_columns")
        if sentinel is not None:
            metric = sentinel.get("metric_value") or {}
            for flagged in metric.get("columns") or []:
                if not isinstance(flagged, dict):
                    continue
                column = flagged.get("column")
                if not column or column == target:
                    continue
                dominant = flagged.get("dominant_sentinel")
                sentinels = (
                    [dominant]
                    if isinstance(dominant, str) and dominant
                    else [str(token) for token in (metric.get("sentinel_tokens") or [])]
                )
                if not sentinels:
                    continue
                suggestions.append(
                    {
                        "action_id": "sentinel_to_null",
                        "params": {"sentinals": sentinels, "columns": [column]},
                        "reason": (
                            "finding core_stat_sentinel_string_columns: column "
                            f"{column!r} encodes {flagged.get('sentinel_ratio', 0):.0%} "
                            f"missingness as sentinel strings ({sentinels}); "
                            "sentinel_to_null recodes them to explicit nulls"
                        ),
                    }
                )

        # 2) leakage: what_to_ignore matches + AUROC offenders -> drop_leakage_columns
        leakage_columns: list[str] = []
        guidance_patterns: list[str] = []
        for guidance in to_ignore:
            text = " ".join(
                str(guidance.get(key, ""))
                for key in ("field_pattern", "reason", "handling_instruction", "pitfalls")
            )
            if not _LEAKAGE_HINT_RE.search(text):
                continue
            for column in guidance.get("matched_columns") or []:
                if column != target and column not in leakage_columns:
                    leakage_columns.append(column)
                    guidance_patterns.append(
                        str(guidance.get("field_pattern") or "leakage guidance")
                    )
        auroc = findings.get("core_stat_target_leakage_auroc")
        if auroc is not None:
            metric = auroc.get("metric_value") or {}
            offenders = []
            if isinstance(metric.get("top_offender"), dict):
                offenders.append(metric["top_offender"])
            offenders.extend(
                offender
                for offender in metric.get("all_offenders") or []
                if isinstance(offender, dict)
            )
            for offender in offenders:
                column = offender.get("feature")
                if column and column != target and column not in leakage_columns:
                    leakage_columns.append(column)
        if leakage_columns:
            reason_bits = [
                f"what_to_ignore leakage guidance ({'; '.join(sorted(set(guidance_patterns)))}) "
                f"matches {leakage_columns}"
            ]
            if auroc is not None:
                top = (auroc.get("metric_value") or {}).get("top_offender") or {}
                reason_bits.append(
                    "finding core_stat_target_leakage_auroc flags feature "
                    f"{top.get('feature')!r} with rank-AUROC {top.get('auroc')}"
                )
            suggestions.append(
                {
                    "action_id": "drop_leakage_columns",
                    "params": {"columns": leakage_columns},
                    "reason": "; ".join(reason_bits)
                    + "; drop_leakage_columns removes the flagged columns",
                }
            )

        # 3) duplicate-rows finding -> dedupe_rows
        duplicates = findings.get("core_stat_duplicate_rows")
        if duplicates is not None:
            metric = duplicates.get("metric_value") or {}
            suggestions.append(
                {
                    "action_id": "dedupe_rows",
                    "params": {"keep": "first"},
                    "reason": (
                        "finding core_stat_duplicate_rows: "
                        f"{metric.get('duplicate_rows')} of {metric.get('total_rows')} rows "
                        f"are exact duplicates ({metric.get('ratio', 0):.1%}); "
                        "dedupe_rows(keep='first') removes them"
                    ),
                }
            )

        # 4) failing PHI gates -> quarantine_pii(mask) on the flagged columns
        for gate in gates:
            if gate.get("passed"):
                continue
            gate_id = str(gate.get("gate_id") or "")
            if not any(token in gate_id.lower() for token in _PHI_GATE_TOKENS):
                continue
            columns = [
                column
                for column in gate.get("affected_columns") or []
                if column and column != target
            ]
            if not columns:
                continue
            suggestions.append(
                {
                    "action_id": "quarantine_pii",
                    "params": {"columns": columns, "method": "mask"},
                    "reason": (
                        f"gate {gate_id} FAILED: {str(gate.get('details') or '')[:160]}; "
                        f"quarantine_pii(method='mask') de-identifies {columns}"
                    ),
                }
            )

        # 5+6) profiler-tagged columns: string-dated temporal -> parse_dates;
        #      dirty numerics (currency strings) -> parse_dirty_numeric
        for column in getattr(profile, "columns", None) or []:
            name = getattr(column, "name", None)
            if not name or name == target or name in leakage_columns:
                continue
            dtype = str(getattr(column, "dtype", "") or "")
            tags = set(getattr(column, "semantic_tags", None) or [])
            samples = [
                value
                for value in (getattr(column, "sample_values", None) or [])
                if isinstance(value, str)
            ]

            if dtype == "datetime" or "temporal" in tags:
                if samples and any(
                    self._parse_dates_would_change(name, value) for value in samples[:5]
                ):
                    suggestions.append(
                        {
                            "action_id": "parse_dates",
                            "params": {"columns": [name]},
                            "reason": (
                                f"profiler tags column {name!r} temporal (dtype={dtype}) but "
                                f"its values are raw strings (e.g. {samples[0]!r}); "
                                "parse_dates normalizes them to ISO-8601"
                            ),
                        }
                    )
            if dtype == "numeric" or (tags & {"monetary", "rate_or_ratio", "balance"}):
                dirty = [value for value in samples if _is_dirty_numeric_string(value)]
                if dirty:
                    tag_note = sorted(tags & {"monetary", "rate_or_ratio", "balance"})
                    suggestions.append(
                        {
                            "action_id": "parse_dirty_numeric",
                            "params": {"columns": [name]},
                            "reason": (
                                f"profiler tags column {name!r} "
                                f"{tag_note or ['numeric']} but it holds formatted numeric "
                                f"strings (e.g. {dirty[0]!r}); parse_dirty_numeric coerces "
                                "them to numbers"
                            ),
                        }
                    )

        # 7) group / temporal keys -> leakage-safe split_train_test
        # A repeated entity (customer_id) is the real group key; a row-unique id
        # (order_id) groups nothing, so the panel finding wins over the first identifier.
        panel = findings.get("core_stat_entity_panel_split_risk") or {}
        panel_column = (panel.get("metric_value") or {}).get("primary_entity_column")
        group_column: str | None = (
            panel_column if panel_column and panel_column != target and panel_column not in leakage_columns else None
        )
        time_column: str | None = None
        for column in getattr(profile, "columns", None) or []:
            name = getattr(column, "name", None)
            if not name or name == target or name in leakage_columns:
                continue
            dtype = str(getattr(column, "dtype", "") or "")
            tags = set(getattr(column, "semantic_tags", None) or [])
            if group_column is None and (dtype == "identifier" or "identifier" in tags):
                group_column = name
            elif time_column is None and dtype == "datetime":
                time_column = name
        if group_column is not None:
            suggestions.append(
                {
                    "action_id": "split_train_test",
                    "params": {
                        "test_fraction": 0.2,
                        "keep": "train",
                        "group_column": group_column,
                    },
                    "reason": (
                        (
                            f"column {group_column!r} repeats across rows "
                            "(core_stat_entity_panel_split_risk)"
                            if group_column == panel_column
                            else f"column {group_column!r} is an identifier/group key (profiler tag 'identifier')"
                        )
                        + "; split_train_test(group_column=...) keeps every group "
                        "wholly on one side of the split"
                    ),
                }
            )
        elif time_column is not None:
            suggestions.append(
                {
                    "action_id": "split_train_test",
                    "params": {
                        "test_fraction": 0.2,
                        "keep": "train",
                        "time_column": time_column,
                    },
                    "reason": (
                        f"column {time_column!r} is a datetime key (profiler tag 'temporal'); "
                        "split_train_test(time_column=...) splits chronologically with no "
                        "lookahead"
                    ),
                }
            )

        # 8) class imbalance -> note only, no action
        imbalance = findings.get("core_stat_class_imbalance")
        if imbalance is not None:
            metric = imbalance.get("metric_value") or {}
            imbalanced_targets = [
                entry.get("target")
                for entry in metric.get("imbalanced_targets") or []
                if isinstance(entry, dict)
            ]
            suggestions.append(
                {
                    "action_id": None,
                    "params": {},
                    "reason": (
                        "note (finding core_stat_class_imbalance): minority class below 5% on "
                        f"{imbalanced_targets} — advice only, no auto-action: use stratified "
                        "CV, class weights / resampling inside folds, and report PR-AUC / "
                        "recall instead of raw accuracy"
                    ),
                }
            )

        # 9) P1.4 metric-ambiguity advisory (note only): >= 2 candidate metric
        #    definitions (revenue/gmv/sales/turnover tokens on numeric or
        #    monetary/balance-tagged columns). Ambiguous metric definitions are
        #    a top text-to-SQL failure (ktx mismatched-attribution error,
        #    L03 F15; HN metric ambiguity, L03 F7) — the clarify step, not a
        #    guess. Leakage-flagged candidates are excluded: the leakage
        #    suggestion already proposes dropping them.
        leakage_set = set(leakage_columns)
        metric_candidates = [
            name
            for name in self._metric_candidate_columns(profile)
            if name != target and name not in leakage_set
        ]
        if len(metric_candidates) >= 2:
            suggestions.append(
                {
                    "action_id": None,
                    "params": {},
                    "reason": (
                        f"note (profiler monetary tags on {metric_candidates}): "
                        "clarify which metric definition — ambiguous metric definitions "
                        "are a top text-to-SQL failure (ktx/LinkedIn evidence)"
                    ),
                }
            )

        # 10) P1.4 coverage advisory (note only, FINAL entry): the Round 5
        #     low-evidence directive markers in the harness snapshot mean the
        #     dataset routed to GENERAL on < 0.20 max industry affinity — the
        #     question may be outside the playbook's coverage, so ask for a
        #     data dictionary / metric definition instead of guessing (dbt:
        #     questions outside the model score 0, L03 F31). Read-only,
        #     hasattr/isinstance-guarded consumption of the snapshot markers.
        if self._low_evidence_directive(primary):
            suggestions.append(
                {
                    "action_id": None,
                    "params": {},
                    "reason": (
                        "note (harness directive chk_core_low_evidence_directive): "
                        "question may be outside the playbook's coverage — ask for a "
                        "data dictionary or confirm the metric definition"
                    ),
                }
            )

        return suggestions[:limit]

    @staticmethod
    def _metric_candidate_columns(profile: Any) -> list[str]:
        """Columns carrying a metric-definition token (revenue/gmv/sales/
        turnover) on a numeric dtype or a monetary/balance-tagged column —
        each one a plausible answer to "what is THE revenue column?".
        hasattr/isinstance-guarded: profiles without these attributes yield
        an empty list, never an error."""
        candidates: list[str] = []
        for column in getattr(profile, "columns", None) or []:
            name = getattr(column, "name", None)
            if not isinstance(name, str) or not name:
                continue
            lowered = name.lower()
            if not any(token in lowered for token in _METRIC_TOKENS):
                continue
            dtype = str(getattr(column, "dtype", "") or "")
            tags = set(getattr(column, "semantic_tags", None) or [])
            if dtype == "numeric" or tags & {"monetary", "balance"}:
                candidates.append(name)
        return candidates

    @staticmethod
    def _low_evidence_directive(primary: Any) -> bool:
        """True when the harness snapshot's primary payload carries the
        Round 5 low-evidence markers: the ``chk_core_low_evidence_directive``
        checklist item or the "LOW DOMAIN EVIDENCE" section in the prompt
        directive. Read-only and guarded — snapshots predating Round 5 (or
        payloads without the fields) simply report False."""
        if not isinstance(primary, dict):
            return False
        checklist = primary.get("agent_checklist")
        if isinstance(checklist, (list, tuple)):
            for item in checklist:
                if (
                    isinstance(item, dict)
                    and item.get("item_id") == "chk_core_low_evidence_directive"
                ):
                    return True
        directive = primary.get("system_prompt_directive")
        return isinstance(directive, str) and "LOW DOMAIN EVIDENCE" in directive

    @staticmethod
    def _parse_dates_would_change(column: str, value: str) -> bool:
        """Probe the registered parse_dates action on one cell: True when the
        value would be normalized (i.e. it is a parseable, non-ISO string date)."""
        _, apply_fn, _ = get_action("parse_dates")
        probe = apply_fn([{column: value}], {"columns": [column]})
        if not probe:
            return False
        return probe[0].get(column) != value

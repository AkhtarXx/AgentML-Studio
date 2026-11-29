"""PreprocessExecutor — guarded preprocessing: harness gates fire at transform time.

Contract (studio/CONTRACTS.md, "executor.py + prep_session.py")::

    class PreprocessExecutor(lake: DataLake):
      - apply(dataset, action_id, params, force=False) -> ActionResult
      - run_recipe(dataset, steps, stop_on_blocker=True) -> list[ActionResult]

apply() flow::

    rows_before   = lake.get_rows(dataset)          # latest stored version
    before_harness = lake.run_harness(dataset)      # cached full orchestrator run
          |
          v
    new_rows = apply_fn(rows_before, params)        # pure action; result validated list[dict]
          |
          v
    after_harness = lake.run_harness(dataset, sample_rows=new_rows)
          |         # ad-hoc pre-save run on the content-hash cache key: the
          |         # orchestrator builds the temp profile via
          |         # profile_tabular_data(dataset, new_rows) — exactly the
          |         # harness the saved version would get
          v
    gate_diff / findings_diff (studio.lineage) + emitted code file at
    root/code/<entry_id>.py (code_fn output under a review header)
          |
          v
    BLOCK DECISION — the guard callable (PrepSession provides it; the executor
    never duplicates block logic). guard(dataset, action_id, params, context)
    -> (blocked, blocked_reason, notes).
          |
          +-- blocked and not force -> lineage recorded with blocked=True;
          |                             the version is NOT saved
          +-- allowed (or force)    -> lake.save_version(dataset, new_rows) and
                                      lineage appended

``force=True`` overrides a block: the version IS saved, the ActionResult
carries a ``'forced: ...'`` note, and the lineage entry keeps a
``"overridden by force: ..."`` marker in ``blocked_reason`` (with
``blocked=False``) so the override stays auditable.

Without a guard the executor applies everything (it is the transport, not the
policy); ``PrepSession`` is the guarded front door users are meant to use.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from studio import lineage
from studio.actions import get_action
from studio.actions.domain import (
    PII_FORBIDDEN_PARAMS,
    PII_SECRET_PARAM,
    redact_pii_params,
    reject_model_secrets,
    resolve_pii_secret,
)
from studio.datalake import DataLake
from studio.types import ActionResult, LineageEntry

__all__ = ["PreprocessExecutor", "GuardResult", "GuardCallable"]

#: Guard verdict: ``(blocked, blocked_reason, advisory_notes)``. ``notes`` are
#: surfaced on the ActionResult even when nothing blocks (e.g. resolved gates).
GuardResult = tuple[bool, "str | None", "list[str]"]

#: Guard contract: ``(dataset, action_id, params, context) -> GuardResult``.
#: ``context`` carries everything the block rules need and nothing they don't:
#: rows_before / new_rows / columns_before / columns_after / before_harness /
#: after_harness / gate_diff / findings_diff / profile / force.
GuardCallable = Callable[[str, str, dict[str, Any], dict[str, Any]], GuardResult]

_CODE_FILE_HEADER = (
    "# auto-generated reviewable code - studio.PreprocessExecutor\n"
    "# review before running. inside the studio the equivalent stdlib action\n"
    "# ran through the harness-guarded executor; this snippet is the pandas\n"
    "# equivalent for your own pipeline.\n"
)


def _columns_of(rows: list[dict[str, Any]]) -> list[str]:
    """Union of row keys, first-seen order (mirrors the profiler's column order)."""
    seen: dict[str, None] = {}
    for row in rows:
        for key in row:
            seen.setdefault(key, None)
    return list(seen)


def _pii_apply_and_record_params(
    action_id: str,
    params: dict[str, Any],
    explicit_secret: str | None,
    root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Round 7 P0.4 (L14 F21): split quarantine_pii params into the dict the
    ACTION applies with and the REDACTED dict every record uses (lineage
    params, the emitted code file, the ActionResult the model sees).

    * model-supplied ``salt``/``secret`` params are rejected with a clear
      error — a model-settable secret is the same anti-pattern as the
      model-settable force flag (P0.1), and a salt written to lineage leaves
      low-entropy identifiers brute-forceable;
    * any model-supplied copy of the private secret channel
      (``PII_SECRET_PARAM``) is dropped BEFORE the operator-held secret is
      resolved (explicit operator argument -> env AGENTML_PII_KEY ->
      the lake's auto-generated, operator-settable ``.pii_key`` file), so an
      injected value can never become the HMAC key;
    * hash applies record ``method: "hmac-sha256"`` plus the key REFERENCE in
      lineage/emitted code — the secret itself never reaches any of them
      (nor the guard's blocked_reason, which echoes params).

    Every other action passes both dicts through unchanged.
    """
    if action_id != "quarantine_pii":
        return params, params
    reject_model_secrets(params)
    clean = {k: v for k, v in params.items() if k != PII_SECRET_PARAM}
    if clean.get("method", "mask") != "hash":
        return clean, clean
    secret, key_reference = resolve_pii_secret(explicit_secret, root)
    apply_params = dict(clean)
    apply_params[PII_SECRET_PARAM] = secret
    return apply_params, redact_pii_params(clean, key_reference)


class PreprocessExecutor:
    """Applies registered actions through the harness, emitting code + lineage.

    The executor owns the PIPELINE (before/after harness runs, diffs, code
    emission, versioning, lineage); the BLOCK RULES live in the guard callable
    so they are defined in exactly one place (:class:`studio.prep_session.PrepSession`).
    """

    def __init__(self, lake: DataLake, guard: GuardCallable | None = None) -> None:
        self.lake = lake
        self.guard = guard

    # ------------------------------------------------------------------ apply

    def apply(
        self,
        dataset: str,
        action_id: str,
        params: dict[str, Any] | None = None,
        force: bool = False,
        pii_secret: str | None = None,
    ) -> ActionResult:
        """Apply one action to the latest version; block, save, and record lineage.

        Raises ``KeyError`` for an unknown action_id (registry message lists all
        actions) and ``ValueError`` for invalid params/rows shapes or an
        unregistered dataset (from the lake).

        ``pii_secret`` is the Round 7 P0.4 operator-only channel for
        ``quarantine_pii(method="hash")``: an explicit HMAC key from the
        operator API. It is NEVER an MCP/model argument — params carrying
        ``salt``/``secret`` are rejected; when unset the key resolves from env
        ``AGENTML_PII_KEY`` or the lake's operator-settable ``.pii_key``
        file. The secret reaches ONLY the action call: lineage params, the
        emitted code and the ActionResult record ``method: "hmac-sha256"`` and
        the key REFERENCE instead.
        """
        lake = self.lake
        if params is not None and not isinstance(params, dict):
            raise ValueError(f"params must be a dict, got {type(params).__name__}")
        safe_params = dict(params or {})
        _spec, apply_fn, code_fn = get_action(action_id)  # KeyError when unknown

        # Round 7 P0.4: the operator-held HMAC secret for quarantine_pii
        # hashing never travels in model-visible params — split them into
        # apply-only params (secret on the private channel) and redacted
        # record params (method + key reference) for lineage/code/results.
        apply_params, record_params = _pii_apply_and_record_params(
            action_id, safe_params, pii_secret, lake.root
        )

        # 1. before state: rows of the latest version + the cached full harness run
        rows_before = lake.get_rows(dataset)
        columns_before = _columns_of(rows_before)
        before_harness = lake.run_harness(dataset)

        # 2. the pure action + result-shape validation
        new_rows = apply_fn(rows_before, apply_params)
        if not isinstance(new_rows, list):
            raise ValueError(
                f"action {action_id!r} returned invalid rows: expected list[dict], "
                f"got {type(new_rows).__name__}"
            )
        if any(not isinstance(row, dict) for row in new_rows):
            raise ValueError(
                f"action {action_id!r} returned invalid rows: every row must be a dict "
                f"(got {[type(row).__name__ for row in new_rows[:3]][:1]} ...)"
            )
        columns_after = _columns_of(new_rows)

        # 3. after state: pre-save harness on the candidate rows (temp profile via
        #    profile_tabular_data(dataset, new_rows) inside the orchestrator; cached
        #    under the content-hash key so identical candidates never re-run).
        after_harness = lake.run_harness(dataset, sample_rows=new_rows)

        # 4. diffs + reviewable code file (written for blocked applies too — the
        #    audit trail shows exactly what WOULD have run).
        gate_diff = lineage.gate_diff(before_harness, after_harness)
        findings_diff = lineage.findings_diff(before_harness, after_harness)
        emitted_code = code_fn(record_params, {"dataset": dataset, "columns": columns_before})
        entry = lineage.new_entry(
            dataset=dataset,
            action_id=action_id,
            params=record_params,
            rows_before=len(rows_before),
            rows_after=len(new_rows),
            columns_before=columns_before,
            columns_after=columns_after,
            emitted_code=emitted_code,
            gate_diff=gate_diff,
            findings_diff=findings_diff,
            # Round 7 tamper evidence (integrator verification fix): bind the
            # actual input/output DATA into the entry so a flipped cell is
            # detected by chain verification, not only metadata edits.
            content_hash_in=lineage.content_hash(rows_before, columns_before),
            content_hash_out=lineage.content_hash(new_rows, columns_after),
        )
        self._write_code_file(lake.code_path(entry.entry_id), entry, emitted_code)

        # 5. block decision — delegated to the guard (PrepSession owns the rules)
        notes: list[str] = []
        blocked = False
        blocked_reason: str | None = None
        if self.guard is not None:
            context: dict[str, Any] = {
                "rows_before": rows_before,
                "new_rows": new_rows,
                "columns_before": columns_before,
                "columns_after": columns_after,
                "before_harness": before_harness,
                "after_harness": after_harness,
                "gate_diff": gate_diff,
                "findings_diff": findings_diff,
                "profile": lake.get_profile(dataset),
                "force": bool(force),
            }
            blocked, blocked_reason, guard_notes = self.guard(
                dataset, action_id, record_params, context
            )
            notes.extend(guard_notes or [])

        if blocked and not force:
            entry.blocked = True
            entry.blocked_reason = blocked_reason
            lake.append_lineage(entry)
            return ActionResult(
                dataset=dataset,
                action_id=action_id,
                params=record_params,
                rows_before=len(rows_before),
                rows_after=len(new_rows),
                emitted_code=emitted_code,
                gate_diff=gate_diff,
                findings_diff=findings_diff,
                blocked=True,
                blocked_reason=blocked_reason,
                lineage_id=entry.entry_id,
                new_version=None,
                notes=notes,
            )

        if blocked and force:
            # force overrides the guard: save anyway, but keep the audit trail.
            notes.append(f"forced: block overridden ({blocked_reason})")
            entry.blocked_reason = f"overridden by force: {blocked_reason}"

        new_version = lake.save_version(dataset, new_rows)
        lake.append_lineage(entry)
        return ActionResult(
            dataset=dataset,
            action_id=action_id,
            params=record_params,
            rows_before=len(rows_before),
            rows_after=len(new_rows),
            emitted_code=emitted_code,
            gate_diff=gate_diff,
            findings_diff=findings_diff,
            blocked=False,
            blocked_reason=None,
            lineage_id=entry.entry_id,
            new_version=new_version,
            notes=notes,
        )

    # ------------------------------------------------------------------ recipes

    def run_recipe(
        self,
        dataset: str,
        steps: list[dict[str, Any]],
        stop_on_blocker: bool = True,
    ) -> list[ActionResult]:
        """Apply ``[{action_id, params, force?}, ...]`` in order on the same dataset.

        With ``stop_on_blocker=True`` (default) the run stops AFTER recording the
        first blocked step; with ``stop_on_blocker=False`` it continues on the
        unchanged latest version (a blocked step never saves).
        """
        if not isinstance(steps, (list, tuple)):
            raise ValueError(
                f"steps must be a list of {{action_id, params}} dicts, got {type(steps).__name__}"
            )
        results: list[ActionResult] = []
        for index, step in enumerate(steps):
            if not isinstance(step, dict) or "action_id" not in step:
                raise ValueError(
                    f"steps[{index}] must be a dict with at least 'action_id', got {step!r}"
                )
            result = self.apply(
                dataset,
                step["action_id"],
                step.get("params") or {},
                force=bool(step.get("force", False)),
            )
            results.append(result)
            if result.blocked and stop_on_blocker:
                break
        return results

    # ------------------------------------------------------------------ plumbing

    @staticmethod
    def _write_code_file(path: Path, entry: LineageEntry, emitted_code: str) -> None:
        """Write the review header + the action's pandas snippet to ``root/code/<entry_id>.py``."""
        header = (
            _CODE_FILE_HEADER
            + f"# lineage entry : {entry.entry_id}\n"
            + f"# dataset       : {entry.dataset}\n"
            + f"# action        : {entry.action_id} {entry.params!r}\n"
            + f"# rows          : {entry.rows_before} -> {entry.rows_after}\n"
            + f"# generated_at  : {entry.created_at}\n"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(header + emitted_code.rstrip("\n") + "\n", encoding="utf-8")

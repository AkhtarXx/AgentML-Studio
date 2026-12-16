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
citing the finding_id / gate_id / profiler tag it came from. NUMERIC sentinel
semantics are wired too (KC2 3.3): findings from the CORE numeric sentinel
screen, and domain findings whose recommended_action names sentinel mapping
(banking BNK-FIND-07 on GMSC: "Map sentinel codes to NaN ..."), produce
``sentinel_to_null`` suggestions with the DETECTED values pre-filled —
recovered from the full stored version, because the finding's row sample can
miss rare sentinel values (KC2 3.1 saw values=[98.0]; the version holds 96
and 98). Two Round 7
P1.4 advisories are note-only (``action_id=None``): the metric-ambiguity
advisory when >= 2 columns carry competing monetary metric tokens
(revenue/gmv/sales/turnover — ktx/LinkedIn evidence), and the coverage
advisory when the harness directive carries the Round 5 low-evidence
markers (``chk_core_low_evidence_directive`` / "LOW DOMAIN EVIDENCE" — the
question may be outside the playbook's coverage; ask for a data dictionary
instead of guessing).

FIX WAVE 3 (competition campaign, kaggle-reality-check):
  * KC4 3.3 — the skew screen's target_transform_recommendation names the
    registered log_transform action, but the registered action was log(x):
    on HHP's zero-inflated DaysInHospital (0 for 84.52% of members) the
    tool's own recommendation nulled 64,269/76,038 targets while check
    stayed green. suggest() now proposes log_transform WITH the offset the
    target's support demands (offset=1 = log1p, the RMSLE convention
    log(1+x), when any non-null target value is <= 0; offset=0 on strictly
    positive targets — KC1 Ames SalePrice).
  * KC4 3.1 / KC5 3.4 / KC4 WNV 3.2 — a deterministic safety lint on the
    sentinel_to_null proposals: the CORE dominant-value screen's flagged
    value is NOT recoded when it is the column's MODE on a small-set
    code/count grid and sits inside the column's support (Amazon
    ROLE_ROLLUP_1=117961 at 65.7%, WNV NumMosquitos=1 at 21.9% — real
    categories and counts, "following the suggestions as emitted would
    corrupt this dataset"). Documented marker families (GMSC 96/98,
    day-offset -1/999/9999, DAYS_EMPLOYED 365243) are reserved
    missing-markers and always keep firing.
  * KC5 3.4 — parse_dates is only proposed for columns whose sample values
    are ACTUALLY date-parseable inside a plausible year window and span >= 2
    distinct dates; a temporal name token or profiler tag alone is
    insufficient (the profiler typed 6-digit ROLE codes datetime and
    parse_dates nulled them).
  * KC7 3 — derived-feature vocabulary proposals: datetime_parts on
    temporal-typed columns (hour-of-day is half of the +0.112 sealed RMSLE
    the trainer's vocabulary lacked on NYC Taxi) and haversine_distance on
    two lat/lon column pairs (the other half: 0.55616 -> 0.44395 with just
    haversine + hour-of-day).

FIX WAVE 10 BATCH B (prep-apply idempotency — the w5-ts latent bug):
  * ``run_recipe(..., resume=True)`` keys idempotency on the APPLY, not
    the action. The w5-ts field run (web-traffic panel ladder) emitted a
    prep chain of datetime_parts plus FOUR ``grouped_rolling_stats``
    applies sharing one action id (windows 7/28/8-by-dayofweek/365,
    different stats and output names); a connection-flake kernel
    interrupt struck after the gr7 apply had completed and saved its
    version, and the resumer — whose idempotency keyed on the action id
    ALONE — could not tell the four applies apart, so a resumed chain
    could skip the wrong apply or re-apply one twice. The agent had to
    hand-write a synthetic recovery record into its state log
    (colab/w5ts_patch_state.py: "hardened prep idempotency keyed on
    action_id + apply_key") — exactly the failure mode of an idempotency
    ledger kept OUTSIDE the apply transaction. The product fix moves the
    ledger INSIDE — the lineage entry the guarded executor appends is
    written by the same code that saves the version — and keys it per
    apply: a resumed chain skips exactly the steps whose
    ``(action_id, params)`` fingerprint is already in the dataset's
    ALLOWED lineage (allowed = an apply that actually saved a version),
    and applies every other step exactly once, including a step repeated
    inside the same recipe, which dedupes against the run's own
    bookkeeping. The fingerprint is sha256 over the lineage module's
    canonical JSON of ``(action_id, params)`` — the same encoding every
    lineage entry already persists, and the same (action, apply)
    identity the w5-ts agent's hardened ``apply_key`` reached for (the
    rolling actions' ``name`` param, gr7/gr28/grdow8/gr365, is simply
    part of the hashed params). No new state, no new sidecar, and a
    blocked apply (no version saved) never counts as applied.
    ``resume=False`` (the default) keeps the original apply-everything
    semantics byte-for-byte.

FIX WAVE 10 BATCH B (0-sentinel vs legitimate-mode discriminator — KC16 +
KC14b, two measured faces of one bug):
  * route (a) of the numeric-sentinel wiring now suppresses a flagged
    dominant value that is the column's MODE and sits IN BAND by the
    wave-8-B convention definition (inside the rest of the support, or
    short of the >= 2-step out-of-band clearance) — Porto's ps_car_12 =
    0.316 (= sqrt(0.1), the column's legitimate irrational mode) must
    never get a sentinel_to_null proposal (KC14b Result 6: it did).
  * A 0-dominant value on SEMANTIC-PRIOR columns (year/date tokens,
    gps/lat/long, population/count/amount) qualifies as a sentinel
    CANDIDATE: the CORE screen flags it (sota_stats 9b) and the
    proposal carries the measured KC16 winners-repair citation
    (construction_year/gps_height/population are 0-coded missingness the
    winners median-repaired — matthew_brown_iowa [V]) — the repair gap
    KC16 re-priced on comp #3 after prep suggest proposed nothing.

WAVE 12 B1 (goal/dictionary citation wiring — Panel-3 gaps #4 + the GOAL step):
  * ``suggest()`` gives operator-declared DO-NOT-USE columns the same
    exclusion treatment as ``what_to_ignore`` leakage guidance: they join the
    ``drop_leakage_columns`` proposal, cited to their source — the imported
    user dictionary (``dictionary_v<N>.json`` sidecar; role ``do_not_use``)
    or the recorded goal contract (``goal_v<N>.json``; constraints.
    do_not_use_columns). Absent sidecars change nothing (byte-identical
    suggestions).
  * a recorded goal is cited once, note-only (task/target/metric/success), so
    the proposal list reads against the owner's recorded intent.

FIX WAVE 7 (KC14 Porto §"The sentinel whiff"), REWORKED WAVE 8 BATCH B
(W4-B real-Porto re-run — the measured FAIL of the wave-7 form):
  * the convention-aware sentinel screen (core_stat_sentinel_convention)
    wires into sentinel_to_null with the DETECTED convention value pre-filled
    on ALL carrier columns: one out-of-band marker value (Porto's famous
    −1=missing: 13 carriers, 846,458 cells, one at 69.1%, the per-column
    screens flagged 2 columns and MISSED 12/13) present at >=1% share in >=3
    columns — the VALUE's cross-column presence, not per-column dominance
    (W4-B: only 2/13 real carriers clear a >20% bar — 69.09% and 44.78%;
    ps_reg_03 misses at 18.10%), and every out-of-band carrier joins the
    proposal down to a single cell. The wave-3 lint is deliberately NOT
    applied to this route: the lint exists for in-band code MODES (Amazon's
    117961, WNV's NumMosquitos=1), while convention markers are out-of-band
    by construction — and Porto's −1 sits one step below a 0-anchored
    support, inside the lint's tolerance, so linting this route would
    suppress the exact convention the screen exists to catch. The route runs
    AFTER the domain-finding route so documented marker families keep their
    fuller recovered value sets (KC2 3.1's [96, 98] must never degrade to
    the single extreme marker [98]).
"""
from __future__ import annotations

import ast
import hashlib
import re
from typing import Any, Callable

from libs.harness_core.profiler import parse_dirty_numeric
from libs.harness_core.sota_stats import (
    _SENTINEL_CONVENTION_GAP,
    _zero_sentinel_semantic_prior,
)
from studio.actions import get_action, parse_datetime, row_count_before_after
from studio.datalake import DataLake
from studio.executor import GuardResult, PreprocessExecutor
from studio.lineage import canonical_json
from studio.types import ActionResult, LineageEntry

__all__ = ["PrepSession"]

_BLOCKER_SEVERITY = "blocker"

#: Numeric-sentinel suggestion wiring (KC2 3.3,
#: docs/research/2026-practitioner-research/kaggle-reality-check/
#: KC2_give_me_some_credit.md): BNK-FIND-07 fired verbatim on GMSC — its
#: recommended_action says "Map sentinel codes to NaN ..." — yet the engine
#: wired only the CORE *string*-sentinel finding into sentinel_to_null
#: suggestions, so the numeric 96/98 cleanup had to be discovered and typed
#: by hand. A domain finding carries numeric-sentinel semantics when its
#: recommended_action names sentinel mapping: it must mention sentinels AND
#: an explicit null/NaN recoding target.
_SENTINEL_ACTION_RE = re.compile(r"sentinel", re.IGNORECASE)
_SENTINEL_NULL_RE = re.compile(r"nan|null", re.IGNORECASE)

#: Issue-kind substrings of a domain finding's per-column issue strings
#: ("{column}: {kind} values=[...]") -> the value predicate that recovers the
#: DETECTED sentinel values from the STORED version. Mirrors the banking
#: harness's own BNK-FIND-07 detection families (services/banking_harness/
#: harness.py): FICO HELOC -9/-8/-9 codes, the GMSC 96/98 delinquency-count
#: pair, spikes >= 90 on number*-named counts, Home Credit DAYS_EMPLOYED
#: 365243, pdays-style -1/999/9999 markers. The scan runs on the FULL stored
#: version, not the finding's row sample: KC2 phase 3.1's 10,000-row sample
#: showed only values=[98.0] while the version also holds the 5 rows with 96
#: — the suggestion must pre-fill exactly what KC2 applied by hand,
#: {"sentinals": [96, 98], "columns": [...]}.
_SENTINEL_KIND_PREDICATES: tuple[tuple[str, Callable[[float], bool]], ...] = (
    ("96/98 sentinel pair", lambda value: value in (96.0, 98.0)),
    ("sentinel >= 90", lambda value: value >= 90.0),
    ("sentinel-code", lambda value: value in (-9.0, -8.0, -7.0)),
    ("days_employed sentinel", lambda value: value > 100000.0),
    ("day-offset sentinel", lambda value: value in (-1.0, 999.0, 9999.0, 99999.0)),
)

#: Issue strings of a sentinel finding: "{column}: {kind} values=[v1, v2, ...]".
_SENTINEL_ISSUE_RE = re.compile(r"^(?P<column>.+?): (?P<kind>.*?) values=(?P<values>\[.*\])$")

# --------------------------------------------------------------------------
# FIX WAVE 10 BATCH B — prep-apply idempotency keyed on (action, apply)
# (the w5-ts latent bug: four grouped-rolling prep applies sharing one
# action id; a resume keyed on action id alone skipped the wrong apply)
# --------------------------------------------------------------------------

#: Fingerprint length (hex). 16 chars is collision-safe for per-dataset
#: recipe resume bookkeeping while staying readable in notes/lineage text.
_APPLY_FINGERPRINT_CHARS = 16


def _apply_fingerprint(action_id: str, params: dict[str, Any] | None) -> str:
    """Per-APPLY idempotency key: sha256 over the lineage canonical JSON of
    ``(action_id, params)``.

    The w5-ts latent bug: resuming a prep chain after a connection drop,
    the resumer's idempotency check keyed on the action id alone and could
    not distinguish the four grouped-rolling applies it had emitted (same
    ``grouped_rolling_stats`` action, different windows/columns) — a
    resumed chain could skip the wrong apply or re-apply one twice. Keying
    on the full apply identity (action + params, canonically encoded with
    the SAME ``canonical_json`` every lineage entry persists so stored
    entries and re-sent steps can never disagree on the encoding) makes
    each of those four applies a distinct, unambiguous tag. Deterministic:
    dict key order never matters (``canonical_json`` sorts keys)."""
    payload = canonical_json([action_id, dict(params or {})])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:_APPLY_FINGERPRINT_CHARS]


def _apply_fingerprint_of_entry(entry: LineageEntry) -> str:
    """Fingerprint of one stored lineage entry (its recorded params — what
    actually ran, redacted channel included exactly as persisted)."""
    return _apply_fingerprint(entry.action_id, entry.params)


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

# --------------------------------------------------------------------------
# FIX WAVE 3 — suggest-engine safety lint + derived-feature vocabulary
# (docs/research/2026-practitioner-research/kaggle-reality-check/)
# --------------------------------------------------------------------------

#: Plausible calendar years for a parsed date sample (KC5 3.4: the profiler
#: typed 6-digit ROLE codes as datetime and parse_dates was proposed for
#: them — "117961" parses to 1179-06-01, outside any real year range).
_PLAUSIBLE_YEARS = (1900, 2100)

#: Fix Wave 3 sentinel lint (KC5 3.4 / KC4 WNV 3.2): a flagged dominant
#: value is a legitimate categorical/count-code MODE only on a small set of
#: values — a column with hundreds of distinct values is a measurement, and
#: its dominant value stays a sentinel candidate.
_SENTINEL_LINT_MAX_DISTINCT = 256

#: Coarse value grids that mark a column as a code/count/ordinal scale
#: (integers, half/quarter/fifth/tenth steps). 999.99-style decimal
#: defaults fail every step by construction (0.01 is deliberately NOT a
#: grid step: the HPSA-999.99 default must keep firing).
_CODE_GRID_STEPS = (1.0, 0.5, 0.25, 0.2, 0.1)

#: Lat/lon column-name suffixes (KC7 3): "pickup_latitude"/"dropoff_longitude"
#: style names split into a pair token prefix and a coordinate kind.
_LAT_LON_SUFFIX_RE = re.compile(
    r"^(?P<prefix>.*?)(?P<kind>lat|latitude|lng|lon|long|longitude)$"
)

#: Year/period-shaped CODE values ("2011", "201101", "1179Q1", "2909M02") —
#: the shapes the profiler types datetime via the YYYYMM/period rules
#: (KC5 3.4's exact Amazon misfire). Fix wave 4 (R11 §6 item 4): a column
#: whose every sample is one of these carries no timeline below the year,
#: however the values parse.
_YEAR_LIKE_CODE_RE = re.compile(r"^\d{4}([-_]?([Qq][1-4]|[Mm]\d{1,2}|\d{2}))?$")


def _plausible_dates(samples: list[Any]) -> list[Any]:
    """Parse string samples with the shared action-layer parser and keep the
    ones inside the plausible year window. 6-digit category codes parse to
    absurd years ("117961" -> 1179-06-01, "290919" -> 2909-01-09 — KC5 3.4's
    exact ROLE_TITLE/ROLE_CODE misfire) and are dropped here."""
    parsed: list[Any] = []
    for value in samples[:5]:
        if not isinstance(value, str):
            continue
        stamp = parse_datetime(value)
        if stamp is not None and _PLAUSIBLE_YEARS[0] <= stamp.year <= _PLAUSIBLE_YEARS[1]:
            parsed.append(stamp)
    return parsed


def _temporal_samples_look_like_dates(samples: list[Any]) -> bool:
    """KC5 3.4 lint: a temporal dtype/tag or name token alone is INSUFFICIENT
    to propose parse_dates — the samples themselves must be actual
    date-parseable strings, inside the plausible year window, spanning at
    least two distinct dates, with a majority parsing. Unparseable code
    columns ("117961"), implausible-year codes ("2909M02" -> 2909) and
    single-constant columns all fail; "Mar 15, 2020"-style strings pass."""
    window = [value for value in samples[:5] if isinstance(value, str) and value.strip()]
    if len(window) < 2:
        return False
    parsed = _plausible_dates(window)
    if len(parsed) < 2 or len(set(parsed)) < 2:
        return False
    return len(parsed) * 2 >= len(window)


def _samples_support_chronological_split(samples: list[Any]) -> bool:
    """Fix wave 4 (R11 §6 item 4, FIX-6's disclosed residual): the
    chronological-split proposal's own gate — the parse_dates lint applied
    to the split key. The profiler can type YYYYMM-shaped category CODES
    datetime (Amazon-like role_rollup1: "117961"), and keying a
    chronological split on such a column would order rows by a code. The
    temporal column's samples must parse as plausible dates spanning >= 2
    distinct dates; year/period-shaped codes additionally need >= 2
    distinct years (codes within one year carry no real timeline however
    they parse). A column failing the gate yields no chronological
    proposal at all — a later, genuinely date-valued datetime column can
    still key it."""
    if not _temporal_samples_look_like_dates(samples):
        return False
    window = [value for value in samples[:5] if isinstance(value, str) and value.strip()]
    if window and all(_YEAR_LIKE_CODE_RE.fullmatch(value) for value in window):
        parsed = _plausible_dates(window)
        return len({stamp.year for stamp in parsed}) >= 2
    return True


def _observed_datetime_parts(samples: list[Any]) -> list[str]:
    """Datetime parts worth deriving from a temporal column's samples (KC7 3):
    dayofweek and month always; hour only when at least one sample carries a
    real time-of-day (a date-only column would derive a constant 0 hour — the
    same rule studio.features.history_features applies). Deterministic,
    canonical order hour/dayofweek/month."""
    parsed = _plausible_dates(samples)
    if len(parsed) < 2 or len(set(parsed)) < 2:
        return []
    parts = ["dayofweek", "month"]
    if any(
        stamp.hour or stamp.minute or stamp.second or stamp.microsecond for stamp in parsed
    ):
        parts.insert(0, "hour")
    return parts


def _latlon_point_pairs(profile: Any) -> list[tuple[str, str, str]]:
    """Numeric columns whose names split into ``<prefix><lat|lon>`` form
    coordinate points: one (prefix, lat_column, lon_column) triple per
    prefix that carries BOTH kinds, in sorted-prefix order (deterministic;
    haversine is symmetric so pair order only affects text). First column
    wins within a prefix. KC7 3's taxi columns pair as
    ("dropoff", dropoff_latitude, dropoff_longitude) and
    ("pickup", pickup_latitude, pickup_longitude)."""
    points: dict[str, dict[str, str]] = {}
    for column in getattr(profile, "columns", None) or []:
        name = getattr(column, "name", None)
        if not isinstance(name, str) or not name:
            continue
        if str(getattr(column, "dtype", "") or "") != "numeric":
            continue
        match = _LAT_LON_SUFFIX_RE.match(name.lower())
        if match is None:
            continue
        prefix = match.group("prefix").strip("_")
        kind = "lat" if match.group("kind") in ("lat", "latitude") else "lon"
        point = points.setdefault(prefix, {})
        if kind not in point:  # first column of its kind wins, in column order
            point[kind] = name
    return [
        (prefix, point["lat"], point["lon"])
        for prefix, point in sorted(points.items())
        if "lat" in point and "lon" in point
    ]


def _values_on_code_grid(distinct: list[float]) -> bool:
    """True when every distinct value sits on one coarse grid (step 1, 0.5,
    0.25, 0.2 or 0.1) — the value shape of integer codes, counts and
    half-step ordinal scales (HHP's DSFS-recency 0.5s included). The
    999.99/$1.2T decimal-default class fails every grid by construction
    (0.01 is deliberately not a step), so it can never be linted away."""
    for step in _CODE_GRID_STEPS:
        if all(
            abs(value - round(value / step) * step) <= 1e-9 * max(1.0, abs(value))
            for value in distinct
        ):
            return True
    return False


# --------------------------------------------------------------------------
# FIX WAVE 10 BATCH B — the 0-sentinel vs legitimate-mode discriminator
# (KC16's repair gap + KC14b's ps_car_12 false positive: two measured
# faces of one bug in the route-(a) sentinel lint)
# --------------------------------------------------------------------------

#: Closed documented marker values (the route-(b) families' literal
#: members): a flagged dominant value that IS one of these is a reserved
#: missing-marker and the new in-band branch never lints it away — Porto's
#: −1 sits one step below a 0-anchored support, INSIDE the convention band,
#: and must keep firing. Deliberately a CLOSED set (not the open >= 90 /
#: > 100000 predicates): Amazon's 117961 role code is > 100000 yet stays a
#: legitimate in-band mode (KC5 3.4's measured suppression).
_DOCUMENTED_MARKER_VALUES: frozenset[float] = frozenset(
    {-9.0, -8.0, -7.0, -1.0, 96.0, 98.0, 999.0, 9999.0, 99999.0, 365243.0}
)


def _in_band_convention(low: float, high: float, value: float) -> bool:
    """The wave-8-B convention band (libs/harness_core.sota_stats,
    ``core_stat_sentinel_convention``): a marker is OUT of band only below
    the support — and, on a negative support, only clearing it by >= 2
    steps — or >= 2 steps above its top. This is the reference logic for
    the route-(a) lint (KC14b): IN-BAND MODES ARE NEVER SENTINELS, with
    exactly the same band both screens use, so they can never disagree
    about what counts as out-of-band."""
    if value < low:
        return low < 0.0 and value > low - _SENTINEL_CONVENTION_GAP
    if value > high:
        return value - high < _SENTINEL_CONVENTION_GAP - 1e-9
    return True


def _dominant_value_is_legit_code(
    rows: list[dict[str, Any]],
    column: str,
    value: float,
) -> bool:
    """Fix Wave 3 sentinel lint (KC5 3.4 / KC4 WNV 3.2), EXTENDED Fix Wave
    10 batch B (KC14b): True when the CORE numeric sentinel screen's flagged
    dominant value is a legitimate MODE rather than a missing-marker.

    Suppression requires ALL of (measured on the full stored version):

    * the flagged value IS the column's mode (the screen flags the most
      frequent value by construction, but crafted findings are re-verified);
    * the flagged value is NOT a documented marker value (the closed
      route-(b) families — 96/98, -9/-8/-7, -1/999/9999/99999, 365243);
    * the flagged value is IN BAND by the wave-8-B convention definition —
      inside the rest of the support, or short of the >= 2-step
      out-of-band clearance (KC14b Result 6: Porto's ps_car_12 = 0.316 =
      sqrt(0.1), the column's legitimate irrational mode, wrongly proposed
      for sentinel_to_null; the W8-B convention logic is the reference —
      in-band modes are never sentinels, whatever the value grid looks
      like);

    OR the original wave-3 small-set code/count shape:

    * a small set of distinct values (<= :data:`_SENTINEL_LINT_MAX_DISTINCT`)
      — "small integer or small-set categorical" shape;
    * every value on a coarse code/count grid;
    * the flagged value in band within the wave-3 tolerance.

    Evidence pinned by the campaign: Amazon ROLE_ROLLUP_1=117961 on 65.7%
    of rows ("the mode, not a marker"), WNV NumMosquitos mode=1 at 21.9%
    ("would erase 21.9% of real counts"), HHP dsfs_recent=0.5 mode, and
    now Porto's ps_car_12=0.316 — all suppressed; HPSA 999.99 (fractional,
    off-grid, out of band), capped 999 rates and the GMSC 96/98 documented
    pair (route-(b) family, never linted) all keep firing."""
    values = [
        parsed
        for row in rows
        if isinstance(row, dict)
        for parsed in (parse_dirty_numeric(row.get(column)),)
        if parsed is not None
    ]
    if not values or value is None:
        return False
    counts: dict[float, int] = {}
    for number in values:
        counts[number] = counts.get(number, 0) + 1
    # Deterministic mode: highest count, ties broken by repr (mirrors the
    # CORE screen's own tie-break).
    mode = max(counts, key=lambda key: (counts[key], repr(key)))
    if mode != value:
        return False
    distinct = sorted(counts)
    others = [entry for entry in distinct if entry != value]
    if not others:  # single-value column: no support to testify against
        return False
    low, high = others[0], others[-1]
    if value not in _DOCUMENTED_MARKER_VALUES and _in_band_convention(low, high, value):
        # Fix Wave 10 batch B (KC14b Result 6): an in-band mode is never a
        # sentinel — ps_car_12's 0.316 (= sqrt(0.1)) is the column's real
        # modal value, off every code grid yet inside the support, and the
        # old small-set/grid shape rule let it through to a wrong
        # sentinel_to_null proposal. Documented marker values keep firing
        # even in band (Porto's −1 sits one step below a 0-anchored
        # support, inside this band, exactly the convention the wave-7/8-B
        # screen exists to catch).
        return True
    if len(distinct) > _SENTINEL_LINT_MAX_DISTINCT:
        return False
    if not _values_on_code_grid(distinct):
        return False
    tolerance = max(1.0, 0.1 * (high - low))
    return low - tolerance <= value <= high + tolerance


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


def _sentinel_token(value: float) -> int | float:
    """Display form of one detected sentinel value: integral floats become ints
    (96.0 -> 96) so a suggestion's params read exactly like the operator's
    manual apply (KC2 3.6: {"sentinals": [96, 98], ...})."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _detected_sentinel_values(
    rows: list[dict[str, Any]],
    column: str,
    predicate: Callable[[float], bool],
) -> list[float]:
    """Distinct values of ``column`` matching the sentinel-family predicate,
    ascending — the DETECTED sentinel values on the full stored version (the
    numeric sentinels the finding fired on; see ``_SENTINEL_KIND_PREDICATES``)."""
    found: set[float] = set()
    for row in rows:
        parsed = parse_dirty_numeric(row.get(column) if isinstance(row, dict) else None)
        if parsed is not None and predicate(parsed):
            found.add(parsed)
    return sorted(found)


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
        resume: bool = False,
    ) -> list[ActionResult]:
        """Chain actions on one dataset; optionally stop at the first block.

        ``resume=True`` (Fix Wave 10 batch B — the w5-ts latent bug): the
        chain is IDEMPOTENT per apply. Re-sending a recipe after a
        connection drop skips exactly the steps whose (action_id, params)
        fingerprint is already in the dataset's ALLOWED lineage — an entry
        that actually saved a version; a blocked apply never counts — and
        applies every remaining step exactly once, including a step whose
        identical apply already ran earlier in THIS run (the w5-ts
        resumption keyed on the action id alone and could not tell the
        four grouped-rolling applies apart: same action, different
        windows/columns — so a resumed chain could skip the wrong apply or
        re-apply one twice). Skipped steps return an ActionResult carrying
        the ORIGINAL lineage entry id and a ``resume:`` note; nothing new
        is appended to the lineage for a skip. ``resume=False`` (default)
        keeps the executor's original apply-everything semantics."""
        if not resume:
            return self.executor.run_recipe(dataset, steps, stop_on_blocker=stop_on_blocker)
        if not isinstance(steps, (list, tuple)):
            raise ValueError(
                f"steps must be a list of {{action_id, params}} dicts, got {type(steps).__name__}"
            )
        for index, step in enumerate(steps):
            if not isinstance(step, dict) or "action_id" not in step:
                raise ValueError(
                    f"steps[{index}] must be a dict with at least 'action_id', got {step!r}"
                )
        applied = self.applied_applies(dataset)
        results: list[ActionResult] = []
        for step in steps:
            action_id = step["action_id"]
            params = step.get("params") or {}
            fingerprint = _apply_fingerprint(action_id, params)
            entry = applied.get(fingerprint)
            if entry is not None:
                results.append(
                    ActionResult(
                        dataset=dataset,
                        action_id=action_id,
                        params=dict(params),
                        rows_before=entry.rows_before,
                        rows_after=entry.rows_after,
                        blocked=False,
                        blocked_reason=None,
                        lineage_id=entry.entry_id,
                        new_version=None,
                        notes=[
                            f"resume: skipped — this apply (fingerprint {fingerprint}) is "
                            f"already recorded as lineage entry {entry.entry_id} "
                            f"(action {entry.action_id!r} with identical params, "
                            f"{entry.rows_before} -> {entry.rows_after} rows); idempotency "
                            "is keyed per (action, apply), not per action id"
                        ],
                    )
                )
                continue
            result = self.executor.apply(
                dataset,
                action_id,
                params,
                force=bool(step.get("force", False)),
            )
            results.append(result)
            if result.blocked:
                # A blocked apply saved no version — resuming must retry it,
                # so it never joins the applied set.
                if stop_on_blocker:
                    break
                continue
            # Register the just-applied fingerprint for within-recipe dedupe
            # (a genuinely identical re-apply later in the SAME steps list
            # skips against the run's own bookkeeping). The entry is re-read
            # from the verified chain and pinned by entry_id — a mismatch
            # (a concurrent writer) simply leaves it unregistered, failing
            # open to the apply-everything semantics instead of wrong-skipping.
            last = self.lake.get_lineage(dataset)[-1]
            if last.entry_id == result.lineage_id:
                applied[fingerprint] = last
        return results

    def applied_applies(self, dataset: str) -> dict[str, LineageEntry]:
        """The dataset's already-applied APPLY fingerprints -> the lineage
        entry that produced them (Fix Wave 10 batch B resume substrate).

        Keys are :func:`_apply_fingerprint` values over each ALLOWED
        lineage entry (``blocked=False``: an entry that actually saved a
        version); blocked applies are excluded by construction. The
        guarded executor's save-version lineage IS the substrate — the
        tag is unambiguous per apply because it hashes (action_id,
        params), not the action id alone. Read-only: the lineage chain is
        verified on load (a tampered trail raises, never silently
        resumes)."""
        return {
            _apply_fingerprint_of_entry(entry): entry
            for entry in self.lake.get_lineage(dataset)
            if not entry.blocked
        }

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

    # ------------------------------------------------------------------ numeric sentinel wiring (KC2 3.3)

    def _numeric_sentinel_suggestions(
        self,
        dataset: str,
        findings: dict[str, dict[str, Any]],
        target: str | None,
        already_proposed: set[str],
    ) -> list[dict[str, Any]]:
        """``sentinel_to_null`` suggestions for findings carrying NUMERIC
        sentinel semantics (KC2 3.3) — the CORE numeric sentinel screen, the
        Fix Wave 7 convention-aware sentinel screen (KC14 Porto), and domain
        findings whose recommended_action names sentinel mapping (BNK-FIND-07's
        own text says "Map sentinel codes to NaN ..." yet the engine used to
        leave that discovery to the operator).

        Columns sharing the same detected sentinel values merge into ONE
        suggestion, mirroring the operator's manual apply (KC2 3.6):
        ``{"sentinals": [96, 98], "columns": [the three delinquency columns]}``.

        Fix Wave 3 safety lint (KC5 3.4 / KC4 WNV 3.2) applies to route (a)
        ONLY: the CORE screen flags the dominant value by construction, so
        its proposals are suppressed when that value is the MODE of a
        small-set in-band code/count column (Amazon's 117961, WNV's
        NumMosquitos=1). Fix Wave 10 batch B extends route (a) on the two
        measured KC14b/KC16 faces: an in-band mode by the wave-8-B
        convention band is suppressed WHATEVER its value grid looks like
        (Porto's ps_car_12=0.316 = sqrt(0.1), KC14b Result 6's live false
        positive), while a 0-dominant value on a SEMANTIC-PRIOR column
        (year/date, gps/lat/long, population/count/amount — the screen's
        zero-sentinel route) is a sentinel CANDIDATE that skips the lint
        and proposes with the KC16 winners-repair citation (the repair gap:
        construction_year/gps_height/population 0-coded at ~35% and prep
        suggest proposed nothing). Route (b) values come from DOCUMENTED
        marker families (96/98 pairs, -9/-8/-7 codes, day-offset
        -1/999/9999/99999, DAYS_EMPLOYED 365243, >= 90 spikes) — reserved
        missing-markers, never linted, so the GMSC 96/98 suggestion keeps
        firing verbatim. Route (c) (Fix Wave 7, KC14 Porto) is never linted
        either, and for the same reason: the convention screen only fires
        on OUT-OF-BAND marker values (below the support or >= 2 steps
        above it), while the lint exists to protect in-band code MODES —
        Porto's −1 sits one step below a 0-anchored support (inside the
        lint's tolerance) and is the exact 12/13-carriers miss the
        convention screen exists to catch.
        """
        groups: dict[tuple[float, ...], dict[str, Any]] = {}
        proposed: set[str] = set(already_proposed)
        rows: list[dict[str, Any]] | None = None  # full stored version, read once, only if needed

        def add(sentinels: list[float], column: str, reason: str) -> None:
            proposed.add(column)
            key = tuple(sentinels)
            group = groups.setdefault(key, {"columns": [], "reasons": []})
            if column not in group["columns"]:
                group["columns"].append(column)
            group["reasons"].append(reason)

        # (a) CORE numeric sentinel screen: one dominant defaulted value per
        # flagged numeric column (the 999.99 / $1.2T class). Fix Wave 3
        # safety lint (KC5 3.4 / KC4 WNV 3.2): the flagged value is NOT
        # proposed when it is the MODE of a small-set code/count column and
        # sits in band — Amazon's ROLE_ROLLUP_1=117961 (65.7%, "the mode,
        # not a marker") and WNV's NumMosquitos=1 (21.9% of real counts)
        # must not be recoded to null. Fix Wave 10 batch B (KC14b): the
        # lint's in-band test is now the wave-8-B convention band, so an
        # in-band CONTINUOUS mode (Porto's ps_car_12=0.316 = sqrt(0.1)) is
        # suppressed too, not only code-grid shapes. Fix Wave 10 batch B
        # (KC16): a 0-dominant value on a SEMANTIC-PRIOR column
        # (year/date, gps/lat/long, population/count/amount — flagged by
        # the screen's zero-sentinel route) qualifies as a sentinel
        # CANDIDATE and skips the mode lint — the semantic prior IS the
        # qualification — carrying the winners-repair citation. Documented
        # marker families keep firing by construction (999.99 is off-grid;
        # capped 999 rates are out of band), and route (b) below is never
        # linted.
        core = findings.get("core_stat_sentinel_numeric_columns")
        if core is not None:
            for flagged in (core.get("metric_value") or {}).get("columns") or []:
                if not isinstance(flagged, dict):
                    continue
                column, value = flagged.get("column"), flagged.get("value")
                if not column or column == target or column in proposed:
                    continue
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                if rows is None:
                    rows = self.lake.get_rows(dataset)
                if float(value) == 0.0 and _zero_sentinel_semantic_prior(column):
                    # (ii) the KC16 repair gap: 0-coded missingness on
                    # semantic-prior columns — the winners' documented
                    # median-repair move — gets its proposal.
                    add(
                        [0.0],
                        column,
                        f"finding core_stat_sentinel_numeric_columns: column {column!r} is 0 on "
                        f"{flagged.get('share', 0):.1%} of its non-null rows — a 0-sentinel on a "
                        "semantic-prior column (year/date, gps/lat/long, population/count/"
                        "amount); 0 there is coded missingness, not a measurement: KC16's "
                        "Pump it Up winners median-repaired exactly this shape "
                        "(construction_year/gps_height/population 0-coded at ~35%, "
                        "matthew_brown_iowa [V])",
                    )
                    continue
                if _dominant_value_is_legit_code(rows, column, float(value)):
                    continue
                add(
                    [float(value)],
                    column,
                    f"finding core_stat_sentinel_numeric_columns: column {column!r} is {value:g} on "
                    f"{flagged.get('share', 0):.1%} of its non-null rows — a defaulted/sentinel "
                    "number corrupting means, standard deviations and bins",
                )

        # (b) domain findings whose recommended_action names sentinel mapping:
        # parse the per-column issue strings, keep only sentinel-kind issues,
        # and recover the DETECTED values from the stored version. The finding's
        # own issues list shows at most the first three sample values (KC2 3.1
        # showed values=[98.0] while the version also holds the five rows with
        # 96), so the full-version scan is what makes the suggestion pre-fill
        # exactly [96, 98]. Fix Wave 8 batch B: this route now runs BEFORE the
        # convention route (c) — the value-centric convention rule fires at a
        # >=1% bar (W4-B: 2/13 Porto carriers cleared the old >20% bar), so it
        # now reaches the documented families too, and it would claim their
        # columns with the single EXTREME marker only (98), degrading KC2 3.1's
        # hard-won [96, 98] to [98]; the documented-family recovery keeps
        # priority. Skips whatever route (a) already proposed.
        for finding in findings.values():
            if finding.get("finding_id") in (
                "core_stat_sentinel_string_columns",
                "core_stat_sentinel_numeric_columns",
                "core_stat_sentinel_convention",
            ):
                continue  # handled by the dedicated blocks
            action_text = str(finding.get("recommended_action") or "")
            if not (_SENTINEL_ACTION_RE.search(action_text) and _SENTINEL_NULL_RE.search(action_text)):
                continue
            finding_id = str(finding.get("finding_id") or "domain_finding")
            for issue in (finding.get("metric_value") or {}).get("issues") or []:
                match = _SENTINEL_ISSUE_RE.match(str(issue))
                if match is None:
                    continue
                column = match.group("column")
                kind = match.group("kind")
                if "sentinel" not in kind.lower():
                    continue  # an issue kind without sentinel semantics (e.g.
                    # "extreme utilization > 150%") must never become a
                    # sentinel_to_null proposal
                if not column or column == target or column in proposed:
                    continue
                predicate = next(
                    (pred for token, pred in _SENTINEL_KIND_PREDICATES if token in kind), None
                )
                if predicate is not None:
                    if rows is None:
                        rows = self.lake.get_rows(dataset)
                    sentinels = _detected_sentinel_values(rows, column, predicate)
                else:
                    # Unknown sentinel family: fall back to the values the
                    # issue string itself lists (deduped; the finding truncates
                    # to three — best effort, documented here).
                    try:
                        listed = ast.literal_eval(match.group("values"))
                    except (ValueError, SyntaxError):
                        continue
                    sentinels = sorted(
                        {
                            float(value)
                            for value in listed or []
                            if isinstance(value, (int, float)) and not isinstance(value, bool)
                        }
                    )
                if not sentinels:
                    continue
                add(
                    sentinels,
                    column,
                    f"finding {finding_id}: column {column!r} carries {kind} (detected values "
                    f"{[_sentinel_token(value) for value in sentinels]} on the stored version); "
                    "its recommended_action maps sentinel codes to NaN",
                )

        # (c) Fix Wave 7 (KC14 Porto — the −1=missing convention), REWORKED
        # wave 8 batch B (W4-B real-Porto FAIL: only 2/13 carriers clear a
        # >20% per-column bar — 69.09% and 44.78%; ps_reg_03 misses at
        # 18.10%): the value-centric convention screen names ONE out-of-band
        # marker value present (>=1% share) in >=3 columns and EVERY
        # out-of-band carrier column of that value, down to a single cell;
        # propose sentinel_to_null with the DETECTED value pre-filled on ALL
        # carrier columns at once (the Porto repair the per-column screens
        # could never propose: 12/13 carriers missed, "the sentinel screen
        # flagged 2 columns (1 real −1 cell + 1 zero-cell)"). Never linted —
        # see the docstring for why the wave-3 lint must not apply to
        # out-of-band convention markers. Runs AFTER route (b) and skips
        # whatever (a)/(b) already proposed, so documented families keep
        # their fuller recovered value sets (the [96, 98] contract).
        convention = findings.get("core_stat_sentinel_convention")
        if convention is not None:
            convention_metric = convention.get("metric_value") or {}
            convention_value = convention_metric.get("convention_value")
            convention_columns = convention_metric.get("columns") or []
            if isinstance(convention_value, (int, float)) and not isinstance(convention_value, bool):
                for flagged in convention_columns:
                    if not isinstance(flagged, dict):
                        continue
                    column = flagged.get("column")
                    if not column or column == target or column in proposed:
                        continue
                    share = float(flagged.get("share") or 0.0)
                    share_text = f"{share:.1%}" if share >= 0.001 else "under 0.1%"
                    add(
                        [float(convention_value)],
                        column,
                        f"finding core_stat_sentinel_convention: column {column!r} shares the "
                        f"out-of-band sentinel value {convention_value:g} with "
                        f"{max(convention_metric.get('column_count', len(convention_columns)) - 1, 0)} "
                        f"other column(s) at {share_text} of its rows — a cross-column "
                        f"missing-marker convention (KC14 Porto: the per-column screens "
                        f"missed 12/13 −1 carriers; W4-B: only 2/13 clear a >20% bar)",
                    )

        suggestions: list[dict[str, Any]] = []
        for sentinels, group in groups.items():
            tokens = [_sentinel_token(value) for value in sentinels]
            suggestions.append(
                {
                    "action_id": "sentinel_to_null",
                    "params": {"sentinals": tokens, "columns": group["columns"]},
                    "reason": "; ".join(group["reasons"])
                    + f"; sentinel_to_null recodes {tokens} to explicit nulls",
                }
            )
        return suggestions

    # ------------------------------------------------------------------ suggestions

    def suggest(self, dataset: str, limit: int = 10) -> list[dict[str, Any]]:
        """Harness-driven action suggestions for the latest version of ``dataset``.

        Sources (in contract order): the core sentinel-string finding, the
        NUMERIC sentinel findings (KC2 3.3 wiring: the core numeric sentinel
        screen plus domain findings whose recommended_action names sentinel
        mapping, e.g. BNK-FIND-07 on GMSC — both -> sentinel_to_null with the
        detected values pre-filled; Fix Wave 3 lint: the CORE route's flagged
        dominant value is suppressed when it is the in-band MODE of a
        small-set code/count column), the Fix Wave 7 convention-aware
        sentinel finding (KC14 Porto, REWORKED wave 8 after the W4-B
        real-data FAIL: one out-of-band marker value present at >=1% share
        in >=3 columns -> sentinel_to_null with the value pre-filled on ALL
        carrier columns — down to the single-cell carrier — never linted,
        and after the domain-finding route so documented families keep their
        fuller recovered value sets), the skew screen's
        target_transform_recommendation (Fix Wave 3, KC4 3.3 -> log_transform
        with the offset the target's support demands: offset=1 = log1p on
        zero-inflated targets, offset=0 on strictly positive ones), leakage
        guidance (what_to_ignore matches + the AUROC leakage screen, plus the
        Fix Wave 5 leak screens: the numeric sum-identity members, the
        multiclass label-map features and the train-only columns), the
        duplicate-rows finding, failing PHI gates, string-dated temporal
        columns (KC5 3.4 lint: only when the samples actually parse as
        plausible distinct dates) each followed by a datetime_parts
        derived-feature proposal (KC7 3), lat/lon column pairs (KC7 3 ->
        haversine_distance), dirty numerics, group/temporal split keys, and
        the class-imbalance note (advice only — ``action_id=None``). Two P1.4
        (Round 7) note-only advisories follow: the metric-ambiguity advisory
        (>= 2 competing monetary metric tokens among revenue/gmv/sales/
        turnover columns — ktx/LinkedIn evidence) and, finally, the coverage
        advisory when the harness directive carries the Round 5 low-evidence
        markers. Every reason cites the finding_id / gate_id / profiler tag
        it was derived from.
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

        # Wave 12 B1 (goal/dictionary citation wiring): operator-declared
        # do-not-use columns — from the IMPORTED user dictionary (Panel-3 gap
        # #4) and the RECORDED goal contract — get the same exclusion
        # treatment as what_to_ignore leakage guidance, with the user source
        # cited. Read-only lake lookups; absent sidecars change nothing.
        user_do_not_use: dict[str, str] = {}
        user_dictionary = self.lake.user_dictionary(dataset)
        if user_dictionary:
            for column, entry in (user_dictionary.get("columns") or {}).items():
                if isinstance(entry, dict) and entry.get("do_not_use"):
                    user_do_not_use.setdefault(
                        column,
                        f"user dictionary v{user_dictionary.get('version')} "
                        f"(source {user_dictionary.get('source')}): role do_not_use",
                    )
        goal_record = self.lake.get_goal(dataset)
        if goal_record:
            goal_constraints = (goal_record.get("goal") or {}).get("constraints") or {}
            for column in goal_constraints.get("do_not_use_columns") or []:
                user_do_not_use.setdefault(
                    column, f"recorded goal v{goal_record.get('version')}: do-not-use constraint"
                )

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

        # 1b) NUMERIC sentinel findings -> sentinel_to_null (KC2 3.3 wiring):
        # the CORE numeric sentinel screen, the Fix Wave 7 convention-aware
        # screen (KC14 Porto) and domain findings whose recommended_action
        # names sentinel mapping (BNK-FIND-07 on GMSC).
        # Columns sharing the same detected sentinel values merge into ONE
        # suggestion — KC2's manual apply was exactly one such group
        # ({"sentinals": [96, 98], "columns": [3 delinquency columns]}).
        string_sentinel_columns = {
            suggestion["params"]["columns"][0]
            for suggestion in suggestions
            if suggestion.get("action_id") == "sentinel_to_null"
            and (suggestion.get("params") or {}).get("columns")
        }
        suggestions.extend(
            self._numeric_sentinel_suggestions(dataset, findings, target, string_sentinel_columns)
        )

        # 1c) FIX WAVE 3 (KC4 3.3): the skew screen's target_transform_
        # recommendation names the registered log_transform action — but the
        # registered action used to be plain log(x), so on a zero-inflated
        # count target the tool's own recommendation nulled the target (HHP
        # DaysInHospital, 0 for 84.52% of members: 64,269/76,038 nulls, check
        # still green). The proposal now carries the offset the target's
        # SUPPORT demands, measured on the stored version: offset=1 = log1p,
        # the RMSLE convention log(1+x) the whole HHP field used, whenever
        # any non-null value is <= 0; offset=0 (plain log) on strictly
        # positive targets — KC1 Ames SalePrice, where the advice was right.
        skew = findings.get("sota_stat_distribution_skew_and_transforms")
        if skew is not None:
            recommendation = (skew.get("metric_value") or {}).get("target_transform_recommendation")
            if isinstance(recommendation, dict) and recommendation.get("registered_action") == "log_transform":
                entries = [
                    entry
                    for entry in recommendation.get("targets") or []
                    if isinstance(entry, dict) and isinstance(entry.get("target"), str) and entry["target"]
                ]
                if target is not None:
                    # The profiler disambiguated ONE target; the proposal
                    # follows it (mismatched entries would be version skew).
                    matching = [entry for entry in entries if entry.get("target") == target]
                    entries = matching or []
                rows: list[dict[str, Any]] | None = None  # full stored version, read once, only if needed
                proposed_transforms: set[str] = set()
                for entry in entries:
                    column = entry["target"]
                    if column in proposed_transforms:
                        continue
                    proposed_transforms.add(column)
                    if rows is None:
                        rows = self.lake.get_rows(dataset)
                    support = [
                        parsed
                        for row in rows
                        if isinstance(row, dict)
                        for parsed in (parse_dirty_numeric(row.get(column)),)
                        if parsed is not None
                    ]
                    if not support:
                        continue
                    non_positive = sum(1 for value in support if value <= 0)
                    if non_positive:
                        suggestions.append(
                            {
                                "action_id": "log_transform",
                                "params": {"column": column, "offset": 1},
                                "reason": (
                                    "finding sota_stat_distribution_skew_and_transforms: "
                                    f"target_transform_recommendation names target {column!r} "
                                    f"(skew {entry.get('skewness')}); {non_positive} of {len(support)} "
                                    "non-null values are <= 0 — plain log(x) would null them (KC4 3.3: "
                                    "HHP DaysInHospital, 0 for 84.52% of members — the tool's own "
                                    "recommendation nulled 64,269/76,038 targets while check stayed "
                                    "green); log_transform(offset=1) = log1p keeps zeros as log(1)=0 — "
                                    "the RMSLE convention log(1+x)"
                                ),
                            }
                        )
                    else:
                        suggestions.append(
                            {
                                "action_id": "log_transform",
                                "params": {"column": column, "offset": 0},
                                "reason": (
                                    "finding sota_stat_distribution_skew_and_transforms: "
                                    f"target_transform_recommendation names target {column!r} "
                                    f"(skew {entry.get('skewness')}); its support is strictly positive, "
                                    "so plain log_transform (offset=0 = log(x)) is safe — the KC1 Ames "
                                    "convention (SalePrice skew 1.88 -> 0.12 after log)"
                                ),
                            }
                        )

        # 2) leakage: what_to_ignore matches + AUROC offenders -> drop_leakage_columns
        leakage_columns: list[str] = []
        guidance_patterns: list[str] = []
        # Wave 12 B1: the operator's do-not-use declarations join the SAME
        # drop proposal (the "exclusion treatment like what_to_ignore"),
        # cited to the user source — dictionary first, then goal.
        for column in sorted(user_do_not_use):
            if column != target and column not in leakage_columns:
                leakage_columns.append(column)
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
        guidance_matched = list(leakage_columns)  # the guidance loop's own contributions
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
        # Fix wave 5 (KC9 §"Caught vs missed", KC11 §3.3): the wave-5 leak
        # screens feed the SAME drop proposal, so a suggestion exists for
        # every leak the harness can name. The sum-identity members are the
        # target's definition (count == casual + registered sealed 0.02206
        # with nothing catching it); the multiclass label-map features are
        # deterministic label oracles (KC11's Descript, blessed "safe" while
        # being a function of the target); the train-only columns are
        # post-outcome candidates caught by PRESENCE (KC11's general
        # Descript/Resolution catch). Each reason bit cites its finding id.
        sum_identity = findings.get("core_stat_target_identity_sum_leak")
        if sum_identity is not None:
            for offender in (sum_identity.get("metric_value") or {}).get("all_offenders") or []:
                if not isinstance(offender, dict):
                    continue
                for column in offender.get("columns") or []:
                    if column and column != target and column not in leakage_columns:
                        leakage_columns.append(column)
        label_map = findings.get("core_stat_target_leakage_multiclass_label_map")
        if label_map is not None:
            for offender in (label_map.get("metric_value") or {}).get("all_offenders") or []:
                column = offender.get("feature") if isinstance(offender, dict) else None
                if column and column != target and column not in leakage_columns:
                    leakage_columns.append(column)
        train_only = findings.get("core_stat_train_only_columns")
        if train_only is not None:
            for column in (train_only.get("metric_value") or {}).get("train_only_columns") or []:
                if column and column != target and column not in leakage_columns:
                    leakage_columns.append(column)
        if leakage_columns:
            reason_bits = []
            if user_do_not_use:
                reason_bits.append(
                    "operator do-not-use declarations: "
                    + "; ".join(
                        f"{column} ({user_do_not_use[column]})"
                        for column in sorted(user_do_not_use)
                        if column in leakage_columns
                    )
                )
            if guidance_matched:
                reason_bits.append(
                    f"what_to_ignore leakage guidance ({'; '.join(sorted(set(guidance_patterns)))}) "
                    f"matches {guidance_matched}"
                )
            if auroc is not None:
                top = (auroc.get("metric_value") or {}).get("top_offender") or {}
                reason_bits.append(
                    "finding core_stat_target_leakage_auroc flags feature "
                    f"{top.get('feature')!r} with rank-AUROC {top.get('auroc')}"
                )
            if sum_identity is not None:
                worst_sum = (sum_identity.get("metric_value") or {}).get("top_offender") or {}
                reason_bits.append(
                    "finding core_stat_target_identity_sum_leak: the target IS the exact sum "
                    f"{worst_sum.get('identity')} (KC9: count == casual + registered sealed "
                    "0.02206 RMSLE with nothing catching it)"
                )
            if label_map is not None:
                worst_map = (label_map.get("metric_value") or {}).get("top_offender") or {}
                reason_bits.append(
                    "finding core_stat_target_leakage_multiclass_label_map: "
                    f"{worst_map.get('feature')!r} is a deterministic label map of "
                    f"{worst_map.get('target')!r} (KC11's Descript case)"
                )
            if train_only is not None:
                train_only_metric = train_only.get("metric_value") or {}
                reason_bits.append(
                    "finding core_stat_train_only_columns: "
                    f"{train_only_metric.get('train_only_columns')} "
                    "exist only in the fit partition (KC11's Descript/Resolution case)"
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
        #      dirty numerics (currency strings) -> parse_dirty_numeric.
        #      FIX WAVE 3: the parse_dates proposal is linted (KC5 3.4) and a
        #      datetime_parts derived-feature proposal follows on genuinely
        #      date-valued temporal columns (KC7 3).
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
                # KC5 3.4 lint: the profiler typed 6-digit ROLE category
                # codes datetime ("parse_dates on ROLE_TITLE and ROLE_CODE")
                # and following the emitted suggestion would have nulled
                # them. The temporal dtype/tag alone is insufficient — the
                # samples must actually parse as plausible dates spanning >= 2
                # distinct values.
                looks_dated = bool(samples) and _temporal_samples_look_like_dates(samples)
                if looks_dated and any(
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
                # KC7 3 derived-feature vocabulary: "+0.112 RMSLE is feature
                # vocabulary ALONE (haversine + hour-of-day)" on the 1.46M-row
                # NYC Taxi probe — hour-of-day is half of that gap and the
                # trainer's Feature vocabulary lacks it (trainer-side TODO in
                # studio/actions/derive.py); the prep layer can derive it now.
                if looks_dated:
                    parts = _observed_datetime_parts(samples)
                    if parts:
                        suggestions.append(
                            {
                                "action_id": "datetime_parts",
                                "params": {"column": name, "parts": parts},
                                "reason": (
                                    f"profiler tags column {name!r} temporal (dtype={dtype}) with "
                                    f"date-valued samples; datetime_parts derives {parts} "
                                    "(KC7 3: hour-of-day + haversine closed +0.112 sealed RMSLE "
                                    "on NYC Taxi — 0.55616 -> 0.44395, 81% of the no-leak winner's "
                                    "depth from those two features alone)"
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

        # 5b) FIX WAVE 3 (KC7 3): two lat/lon column pairs ->
        #     haversine_distance proposal. KC7's sealed NYC Taxi decomposition:
        # "+0.112 RMSLE is feature vocabulary ALONE (haversine + hour-of-day
        # — two derived features the trainer's vocabulary lacks; the reference
        # model reaches 81% of the no-leak winner's depth with just those
        # two)". Standard <prefix>_lat/lon naming pairs the columns
        # deterministically (sorted prefixes, first two points); explicit
        # params override naming when a dataset spells coordinates
        # differently. Haversine is symmetric, so pair order is text-only.
        points = _latlon_point_pairs(profile)
        if len(points) >= 2:
            (prefix_a, lat_a, lon_a), (prefix_b, lat_b, lon_b) = points[0], points[1]
            suggestions.append(
                {
                    "action_id": "haversine_distance",
                    "params": {"lat_a": lat_a, "lon_a": lon_a, "lat_b": lat_b, "lon_b": lon_b},
                    "reason": (
                        f"profiler numeric columns {lat_a!r}/{lon_a!r} and {lat_b!r}/{lon_b!r} "
                        f"form two lat/lon points ({prefix_a!r}, {prefix_b!r}); KC7 3 measured "
                        "+0.112 sealed RMSLE on the 1.46M-row NYC Taxi probe from haversine + "
                        "hour-of-day alone (0.55616 -> 0.44395; 81% of the no-leak winner's depth "
                        "from those two features) — haversine_distance derives the great-circle km "
                        "between the pairs"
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
            elif time_column is None and dtype == "datetime" and _samples_support_chronological_split(
                getattr(column, "sample_values", None) or []
            ):
                # Fix wave 4 (R11 §6 item 4, FIX-6's disclosed residual): a
                # datetime DTYPE alone no longer keys the split — the
                # profiler types 6-digit YYYYMM-shaped category codes
                # datetime (Amazon-like role_rollup1), and a chronological
                # split on them would order rows by a code. The samples must
                # pass the same lint the parse_dates proposal applies; a
                # failing candidate is skipped so a genuinely date-valued
                # datetime column later in the profile can still key it.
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

        # 10) Wave 12 B1 (goal citation wiring): a RECORDED goal contract is
        #     cited once, note-only, so every suggestion reads against the
        #     owner's recorded intent (CRISP-DM business understanding; the
        #     goal_v<N>.json sidecar's task/target/metric). Skipped when no
        #     goal is recorded — the advisory is state-driven, not unconditional.
        if goal_record is not None:
            goal = goal_record.get("goal") or {}
            intent_bits = [f"task {goal.get('task')}"]
            if goal.get("target"):
                intent_bits.append(f"target {goal['target']!r}")
            if goal.get("metric"):
                intent_bits.append(f"metric {goal['metric']!r}")
            suffix = (f"; success: {goal['success']}" if goal.get("success") else "")
            suggestions.append(
                {
                    "action_id": None,
                    "params": {},
                    "reason": (
                        f"note (recorded goal at v{goal_record.get('version')}): the owner wants "
                        f"{', '.join(intent_bits)}{suffix} — price the prep chain against this "
                        "contract (feasibility verdict recorded with it)"
                    ),
                }
            )

        # 11) P1.4 coverage advisory (note only, FINAL entry): the Round 5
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

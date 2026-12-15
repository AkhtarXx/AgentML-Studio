"""State-of-the-Art (SOTA) pure-Python Statistical & Structural Diagnostics Engine."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, datetime
from itertools import combinations, product
from typing import Any

from libs.harness_core.gate_spec import _column_is_phi
from libs.harness_core.models import DatasetProfile, DomainFinding
from libs.harness_core.profiler import (
    _is_null,
    _tokenize_column_name,
    canonical_token,
    parse_dirty_numeric,
)

_BINARY_POSITIVE = {"1", "true", "yes", "y", "default", "fraud", "attrited", "expired", "churned"}
_BINARY_NEGATIVE = {"0", "false", "no", "n", "active", "current", "retained", "home"}

# Wave 3 (KC6 Higgs §3.2, fix 1 — the campaign's #1 systemic bug, confirmed
# three times): the target screens were silenced by ONE character of label
# encoding. On the real 250k-row Higgs mirror the 'Weight' label-oracle (a
# deterministic single-feature AUROC 0.0000 classifier: max signal weight
# 0.00572 < min background weight 0.01953) sat in "Safe features (30)"
# because Label is 's'/'b' and _extract_numeric_series only encoded the
# _BINARY_POSITIVE/_BINARY_NEGATIVE vocabulary — the string label never
# entered the numeric series map, so the single-feature-AUROC,
# collinearity-vs-target, TE-fingerprint and imbalance screen families all
# silently skipped. The controlled counterfactual (KC6 §3.3): the identical
# 250k rows with Label mapped to 0/1 fire CRITICAL core_stat_target_leakage_
# auroc on the same data — "one character of label encoding is the whole
# difference between catch and miss". Titanic (§comp 2) confirmed it on the
# string-label side and Santander's 2016 TARGET survived only because it was
# already numeric. ANY two-valued target column is therefore now encoded 0/1
# deterministically (sorted level order: first level -> 0.0, second -> 1.0),
# with the vocabulary kept as a POSITIVE-CLASS ORIENTATION HINT only — never
# as the gate. Two-valued numeric levels outside the 0/1 convention ({-1, 1},
# {0, 2}, {1, 2}) are normalized onto 0/1 as well: the screens' 0.5 class
# threshold would otherwise misread {1, 2} as two positive classes and skip.
def _binary_level_polarity(raw: Any) -> int | None:
    """Semantic positive/negative polarity of a raw binary level, if known.

    +1 = positive class (bool True, or a _BINARY_POSITIVE string), -1 =
    negative class, 0 = no vocabulary opinion. The hint orients which level
    becomes 1.0; it never gates whether a column gets encoded at all.
    """
    if isinstance(raw, bool):
        return 1 if raw else -1
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in _BINARY_POSITIVE:
            return 1
        if s in _BINARY_NEGATIVE:
            return -1
    return 0


def _binary_target_levels(
    col_name: str,
    rows: list[dict[str, Any]],
) -> dict[Any, float] | None:
    """Deterministic 0/1 level encoding for a two-valued column, or None.

    Collects the column's non-null raw values over ``rows``; when exactly two
    distinct levels exist, maps first-sorted-level -> 0.0 and second -> 1.0.
    The _BINARY_POSITIVE/_BINARY_NEGATIVE vocabulary OVERRIDES sorted order
    when it can orient the pair (yes/no stays yes=1, no=0 whatever the
    alphabet says), preserving every pre-wave-3 semantic orientation. Mixed
    hashability is handled by repr() keys. Multi-valued, one-valued and
    all-null columns return None: regression targets and non-binary columns
    keep the numeric-parse path untouched.
    """
    distinct: dict[Any, Any] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw = row.get(col_name)
        if _is_null(raw):
            continue
        try:
            key = raw
            hash(key)
        except TypeError:
            key = repr(raw)
        if key not in distinct:
            if len(distinct) == 2:
                return None  # third distinct value: not a two-level column
            distinct[key] = raw
    if len(distinct) != 2:
        return None
    (k_a, raw_a), (k_b, raw_b) = distinct.items()
    pol_a = _binary_level_polarity(raw_a)
    pol_b = _binary_level_polarity(raw_b)
    if pol_a == -pol_b and pol_a != 0:
        # Vocabulary orientation hint: positive level -> 1.0 (pre-wave-3
        # behavior for yes/no, true/false, fraud/active pairs).
        positive_key = k_a if pol_a == 1 else k_b
        return {key: (1.0 if key == positive_key else 0.0) for key in (k_a, k_b)}
    # Sorted level order, deterministic for ANY two-valued column:
    # first-sorted level -> 0.0, second -> 1.0 ('b'/'s' -> b=0, s=1 — the
    # Higgs Label case, so signal stays the positive class exactly as in
    # KC6's 0/1 counterfactual).
    first_key = k_a if repr(k_a) < repr(k_b) else k_b
    return {key: (0.0 if key == first_key else 1.0) for key in (k_a, k_b)}


def _stable_key(value: Any) -> Any:
    """Hashable stand-in for a raw cell value (repr fallback) — the profiler's convention."""
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)

# --- CORE universal-statistical-screen guard constants ---------------------------
# Row guards are deliberately high enough that the 4-20 row SOTA/swarm benchmark
# datasets never trigger these screens (no false positives on domain fixtures).
_AUROC_MIN_TOTAL_ROWS = 30   # AUROC leakage screen needs >=30 aligned rows
_AUROC_MIN_CLASS_ROWS = 5    # and >=5 rows in BOTH classes
_AUROC_MIN_DISTINCT_VALUES = 3  # feature must be numeric-ish with >=3 distinct values
_AUROC_MAX_DEVIATION = 0.45  # fire only when |AUROC - 0.5| > 0.45 (AUROC>0.95 or <0.05)
_AUROC_BINARY_MAX_DEVIATION = 0.48  # binary feature: >=98% balanced agreement with the label

_IMBALANCE_MIN_ROWS = 40     # class-imbalance screen needs >=40 labeled rows
_IMBALANCE_MINORITY_SHARE = 0.05  # minority share < 5%

_ZERO_INFLATION_MIN_ROWS = 25    # zero-inflation screen needs >=25 numeric values
_ZERO_INFLATION_SHARE = 0.60     # >60% exact zeros

_MISSINGNESS_MIN_ROWS = 25   # missing-value screen needs >=25 rows in the profile
_MISSINGNESS_RATIO = 0.20    # column null_ratio > 20%

# Fix wave 3 (KC4 HHP §3.3, fix 5b): the pinned target's null share. KC4's
# sharpest self-inflicted wound: the skew gate recommended log_transform on
# the zero-inflated DaysInHospital target (84.52% exact zeros), the
# registered action is log(x) — "Non-positive cells become null" — and the
# applied v2 left the target 64,269/76,038 NULL (84.52%) while `check` stayed
# exit 0 with no blocker; only `explain` caught the missingness delta. This
# screen fires on the TARGET specifically at the very next check/harness run:
# a pinned target this empty is almost never original data — a transform or
# prep action destroyed it.
_TARGET_NULL_SHARE_MIN_ROWS = 25   # guard tier as usual
_TARGET_NULL_SHARE_WARNING = 0.20  # target null share > 20% -> warning
_TARGET_NULL_SHARE_CRITICAL = 0.50 # ... and > 50% -> critical (KC4's 84.52%)

_DUPLICATE_MIN_ROWS = 25     # duplicate-row screen needs >=25 rows
_DUPLICATE_RATIO = 0.02      # duplicate_ratio > 2%
# Fix wave 3 (KC7 §5 finding 1): the identifier-excluded identity key needs
# at least this many non-identifier, non-target columns to carry row identity.
# On order_products__train the exclusion left add_to_cart_order alone and the
# screen read a 99.4% "duplicate" storm where duckDB finds zero real
# (order_id, product_id) pairs; below this bar the screen falls back to the
# full-row-minus-target key instead.
_DUPLICATE_MIN_KEYED_COLUMNS = 2

# P1-6: sentinel-string missingness. '?' is the blind spot — the profiler does
# NOT treat '?' as a null (it stays a "value"), so a 96.9%-'?' column (Diabetes-130
# 'weight') is invisible to null_ratio. The other tokens are already folded into
# null_ratio by the profiler but are reported here too so sentinel-coded missingness
# is visible in one place. Values are compared STRIPPED, so ' ?' counts.
_SENTINEL_STRINGS = frozenset({"?", "na", "n/a", "none", "null", "-"})
_SENTINEL_MIN_ROWS = 25     # sentinel screen needs >=25 rows (guard as usual)
_SENTINEL_RATIO = 0.20      # per-column sentinel share > 20% -> warning

# Fix wave 10 batch B (KC16 DrivenData Pump it Up, "the 0-sentinel repair
# gap"): semantic-prior column-name tokens on which a 0-DOMINANT value is a
# sentinel CANDIDATE. The measured shape: construction_year=0 / gps_height=0
# / population=0 (each ~35% of Pump it Up's rows) are 0-coded missingness —
# the winners' documented median-repair move (matthew_brown_iowa [V]) — yet
# screen 9b skipped them by construction ("exact zeros stay with the
# zero-inflation screen"), whose own >60% bar they also miss, so prep
# suggest proposed nothing. A year column has no year 0; a gps/lat/long
# coordinate's exact 0.0 is the classic missing-coordinates marker;
# population/count/amount columns carry the same missing-as-zero convention.
# Matched against WHOLE name tokens (the shared profiler tokenizer), so
# "ps_car_12" and "role_rollup1" can never match while "construction_year"
# / "gps_height" / "population" do. The prep layer's proposal carries the
# KC16 citation; the screen only names the candidate (warning, "confirm
# with the data owner").
_ZERO_SENTINEL_NAME_TOKENS: frozenset[str] = frozenset(
    {
        "year", "yr", "date",
        "gps", "lat", "latitude", "lon", "long", "longitude",
        "population", "count", "amount", "amt",
    }
)


# Fix wave 7 (KC14 Porto §"The sentinel whiff"), REWORKED wave 8 batch B
# (W4-B Porto re-run — the measured FAIL of the wave-7 form): the
# convention-aware sentinel screen. The per-column screens above fire on one
# column's dominant value and guard ordinal modes with per-column shape rules
# (the bounded integer-scale exclusion, the continuous-stats requirement) —
# exactly how the real Porto run whiffed: the famous −1=missing convention
# (13 carrier columns, 846,458 cells, one at 69.1%) was flagged on 2 columns
# only (1 real −1 cell + 1 zero-cell), MISSING 12/13 carriers. Wave 7 answered
# with a cross-column screen but kept a >20% PER-COLUMN DOMINANCE bar — and
# the W4-B real-data re-run measured that bar's own FAIL: only 2 of 13 real
# carriers clear >20% (ps_car_03_cat 69.09%, ps_car_05_cat 44.78%),
# ps_reg_03 misses at 18.10%, and the remaining 10 sit below 20% each
# (7.17% down to a single cell) — so the wave-7 screen fired on NOTHING on
# the real data, and its unit fixture ("8 carriers at 30-70% each") encoded
# a Porto that does not exist. The wave-8 rule is VALUE-CENTRIC: a convention
# is the SAME out-of-band marker value (−1, 999, 96/98, 365243) appearing in
# >=3 columns at >=1% share each — the VALUE's cross-column presence is the
# signal, not any single column's dominance — and once a value fires, EVERY
# out-of-band carrier joins the finding at any nonzero share (Porto's
# ps_car_12 carries exactly one −1 cell and is as much part of the −1
# convention as the 69.09% carrier). Legitimate ordinal modes rarely agree on
# one value across columns (KC1: OverallCond=5, BedroomAbvGr=3, GarageCars=2
# — all different), and the shape rules keep agreeing-mode false positives
# out (regression-tested, share-independent): the marker must sit OUT OF BAND
# in every carrier — negative markers below the column's support (the
# −1/pdays/DAYS_* family; a bipolar −2..+2 scale's extreme does not qualify
# unless it clears a NEGATIVE support by >=2 steps), positive markers above
# the support top by >=2 scale steps (a binary high level and a Likert/ordinal
# top step are adjacent by construction) — and exact zeros stay with the
# zero-inflation screen exactly as in 9b. The 1% bar is the measured floor
# between "a real low-share carrier" (Porto's 7.17% / 1.93% / 1.56% must
# qualify; the 18.10% carrier must clear it trivially) and "noise": below it,
# a value's carriers count toward the convention only as members, never as
# the >=3 firing witnesses. Residual, disclosed: a negative floor value
# below a non-negative support can convene >=3 columns at >=1% even when it
# is a genuine measurement floor — a data-dictionary confirmation, which is
# what a WARNING is for.
_SENTINEL_CONVENTION_MIN_SHARE = 0.01  # per-carrier presence bar >= 1% (W4-B measured)
_SENTINEL_CONVENTION_MIN_COLUMNS = 3   # >=3 columns sharing one marker value
_SENTINEL_CONVENTION_GAP = 2.0        # markers clear the support's edge by >= 2 steps

# Fix wave 7 (KC14 CTP §"The fake block is REAL" + KC3 §3.5b/§"Spicy"): the
# row-level synthetic-row signature screen. KC14 measured on Santander CTP
# that 50.00% of test rows have ZERO unique values — perfectly separable at
# AUROC 1.0000 by a row-level unique-hit count while the max column-wise
# deviation was +0.0096, invisible to every column-based screen — and the
# plain count features alone were worth +0.01236 AUC (0.893 -> 0.906).
# KC3's expert panel rejected a COLUMN-level uniqueness screen (name-based FP
# fear, and the 2016 Santander control measured clean: 0 columns >90% unique);
# this is the ROW-level form, scoped to the value signature the panel's kill
# test demanded: 2016 control silent (22.82% zero-hit rows but mean
# unique-hits per row 2.64 vs 2.65 across partitions — no uniqueness-carrying
# terrain, no shift), 2019 positive firing (50.00%). The terrain guard is
# what encodes that control: the screen only speaks when a real normal
# cluster exists whose median row carries >= max(3, 25% of screened columns)
# unique values — on low-uniqueness categorical/count terrain a zero-hit row
# is the norm and the screen has nothing to say. Exact zeros of the hit
# count are NOT required: near-zero (<=1) is the signature.
_SYNTHETIC_ROW_MIN_ROWS = 25            # guard tier as usual (4-20 row fixtures stay silent)
_SYNTHETIC_ROW_LOW_HITS = 1             # "near-zero": unique-hit count <= 1
_SYNTHETIC_ROW_LOW_SHARE = 0.05        # >=5% of rows in the near-zero cluster
_SYNTHETIC_ROW_NORMAL_MIN_HITS = 3.0    # normal cluster: >=3 unique values per row...
_SYNTHETIC_ROW_NORMAL_HIT_SHARE = 0.25  # ...and >=25% of the screened columns
_SYNTHETIC_ROW_MIN_COLUMNS = 3          # a 1-2 column table cannot carry the signature
_SYNTHETIC_ROW_PARTITION_MIN_ROWS = 25  # declared partitions need guard-tier rows on BOTH sides
_SYNTHETIC_ROW_PARTITION_SHIFT = 0.10   # low-hit share delta between partitions >= 10pp

# Fix wave 7: the caller-metadata channel declaring train/test ROW partitions
# for the synthetic-row screen's distributional-shift mode — the same channel
# convention as TRAIN_ONLY_TEST_COLUMNS_KEY (wave 5): the value names a COLUMN
# of the screened rows whose per-row values mark partition membership
# ("train"/"test" style; a two-valued marker. The test side is the marker
# matching test/eval/holdout/oos, else the second-sorted marker). Row-index
# declarations are deliberately NOT accepted: sample_rows may be a subsample
# of the stored version, and a marker column survives subsampling while
# absolute indices do not.
TRAIN_TEST_PARTITION_COLUMN_KEY = "train_test_partition_column"

# Competition fix wave 1 (KC1): the extreme-point screen. KC1's verdict on the
# Ames run was that the famous GrLivArea outliers (Ids 524, 1299, verified in
# the data) were "flagged by NOTHING" while every winning workflow removes
# them (Ikram-Saidane: "Outlier removal (5 identified data points)"). The
# screen uses Tukey's FAR-OUT fence (Q1-3*IQR / Q3+3*IQR), not the 1.5x
# review fence: on Ames GrLivArea the far-out fence isolates exactly 4 points
# (Ids 524/692/1183/1299, both famous ones included) where 1.5*IQR sweeps in
# 31 — an extreme-POINT screen must not drown the operator. FP discipline,
# measured on the mirrors: bounded ordinal/count integer scales are excluded
# (the shared _bounded_integer_scale rule: OverallQual/MoSold/dependents-style
# scales stay silent), binary columns and degenerate IQR=0 columns are skipped
# (the zero-inflation screen owns those; the GMSC delinquency counts would
# otherwise flag every nonzero count), and identifier/status roles stay out
# like every other numeric screen. GMSC sanity: DebtRatio (max 329,664) and
# RUOL (max 50,708) surface as extreme points, as KC2's BNK-FIND-07 already
# established they should.
_OUTLIER_MIN_ROWS = 25          # guard tier as usual: swarm fixtures (4-20 rows) stay silent
_OUTLIER_FENCE_IQR = 3.0        # Tukey far-out fence: beyond Q3 + 3*IQR / below Q1 - 3*IQR
_OUTLIER_MAX_LISTED_ROWS = 10   # row positions named per column, most extreme first
_OUTLIER_MAX_COLUMNS = 8        # columns reported, worst beyond-fence share first
_OUTLIER_SYSTEMATIC_SHARE = 0.01  # >=1% beyond the fence: systematic tail (warning), else isolated points (insight)

# P1.1 (Round 7): entity-panel split risk. Entity-like identifier columns
# (patient_/customer_/user_/device_/unit_ style) with rows-per-entity > 1 mean a
# row-level train/test split puts the SAME entity on both sides: EEG
# segment-holdout 99.8% vs subject-holdout 53.0% (chance) —
# doi:10.3389/fnins.2024.1373515; IEEE-CIS fraud AUC 0.997 on seen vs 0.921 on
# unseen client UIDs. Same 25-row guard as the duplicate screen keeps 4-20 row
# swarm fixtures silent.
_ENTITY_MIN_ROWS = 25
# Fix wave 3 (KC7 §5 finding 4): entity advice needs a real panel, not a
# 2-value flag. The entity_panel_split_risk screen advised "group by
# vendor_id" on Instacart's taxi probe where vendor_id has TWO values —
# degenerate advice (a group split over 2 buckets is a coin flip, not an
# entity split). A column must carry at least this many distinct entities
# AND at least this many rows per entity before group-split advice is
# honest. Real panels clear both bars by orders of magnitude (the pinned
# fixtures: 10 patients at 3.0 rows each, 5 hospitals at 6.0; HHP's
# ProviderID at 6.41 rows/provider), so the guard only removes the
# degenerate low-cardinality cases.
_ENTITY_MIN_DISTINCT_ENTITIES = 5
_ENTITY_MIN_ROWS_PER_ENTITY = 1.2

# Fix wave 3 (KC7 §3 + §5 finding 2, fix 4): the regression target-identity
# leak. On the full 1.46M-row NYC Taxi probe, dropoff_datetime sailed through
# every screen while the target is an exact arithmetic function of it —
# trip_duration == dropoff_datetime - pickup_datetime — and adversarial
# validation named dropoff_datetime the top separating feature (AUC 1.00
# entity_shift). The screen: when a REGRESSION target coexists with >=1
# datetime-dtype column, correlate the target with each datetime column's raw
# epoch values AND with every datetime pair's difference; |r| ~= 1.0 flags a
# likely target-identity leak (WARNING). Deterministic and cheap: only runs
# when a datetime column exists, and datetime columns are capped per target.
_DATETIME_LEAK_MIN_ROWS = 30       # aligned rows needed for the correlation
_DATETIME_LEAK_MIN_ABS_R = 0.999   # "correlates ~= 1.0": an exact arithmetic identity
_DATETIME_LEAK_MAX_COLUMNS = 12    # width guard: profile order, deterministic
# Entity-noun evidence beyond the '_id'/'id' token family (canonical substring).
_ENTITY_COMPOUND_WORDS: tuple[str, ...] = (
    "subject",
    "customer",
    "patient",
    "user",
    "device",
    "unit",
)

# Fix wave 5 (KC9 "Caught vs missed" — the numeric sum-identity leak): on the
# real 10,886-row Bike Sharing mirror, count == casual + registered held on
# 10,886/10,886 rows and the leak probe sealed 0.02206 RMSLE — 15.3x "better"
# than the 0.33756 winner — with NOTHING catching it: "the numeric analog of
# KC7's datetime target-identity hole" (which got a screen in wave 3). A
# regression target that is an exact +/-SUM of a small feature subset is the
# target's definition, not a feature. The search is capped (pairs + triples of
# the features most correlated with the target — deterministic width guard),
# needs >=30 aligned rows (the datetime screen's tier) and EVERY aligned row
# must satisfy the identity within a 1e-9 scaled tolerance: exact identities
# only, so noise-added near-identities stay silent.
_SUM_IDENTITY_MIN_ROWS = 30        # aligned rows needed (datetime screen tier)
_SUM_IDENTITY_TOLERANCE = 1e-9     # exact identity with float slack
_SUM_IDENTITY_MAX_FEATURES = 24    # correlation-ranked width guard per target
_SUM_IDENTITY_MIN_DISTINCT = 2     # a constant member cannot carry an identity
_SUM_IDENTITY_ANCHOR_ROWS = 8      # cheap prefilter rows before full verification

# Fix wave 5 (KC11 §3.3 — the campaign's 4th string-label instance): the
# multiclass string-target association screen. Root cause measured on the
# 878,049-row SF Crime mirror: `_binary_target_levels` returns None for k>2,
# so the AUROC family silently skips, and Descript — a deterministic function
# of Category — sat blessed in "Safe features (8)" next to Resolution
# (post-outcome). Chosen design (the spec's cheaper, deterministic branch):
# a string-target vs string-feature exact-match rate — every feature level
# mapping to exactly ONE target class is a label map, the value signature of a
# label oracle. The per-class one-vs-rest AUROC alternative cannot even SEE
# Descript (it is a string column; AUROC needs numeric features) and carries
# forking-path multiplicity besides. Guards keep independent categoricals and
# near-unique keys silent: >=30 aligned rows, 3..100 target classes, 3..500
# feature levels short of one-per-row (TE-fingerprint conventions), and at
# least 3 levels carrying >= 2 rows — determinism evidence that singleton
# levels (trivially pure) cannot fabricate.
_MC_ASSOC_MIN_ROWS = 30              # aligned rows needed (screen guard tier)
_MC_ASSOC_MIN_CLASSES = 3            # k>2 targets; binary is the AUROC family's regime
_MC_ASSOC_MAX_CLASSES = 100          # beyond this a string column is free text, not classes
_MC_ASSOC_MIN_LEVELS = 3             # TE-fingerprint level floor
_MC_ASSOC_MAX_LEVELS = 500           # TE-fingerprint level cap
_MC_ASSOC_MIN_MULTIROW_LEVELS = 3    # pure levels with >= 2 rows: real determinism evidence

# Fix wave 5 (KC11 §3.3 — the general Descript/Resolution catch): train-only
# column detection. The two SF Crime label oracles are caught by PRESENCE, not
# by value — they exist in the fit partition and are absent from the
# declared test partition. The declaration travels on DatasetProfile.metadata
# under this key (a list of column names), the same caller-metadata channel
# every other cross-partition fact uses (OrchestrationRequest.metadata ->
# profile_tabular_data -> profile.metadata), so `check` and the harness both
# consume it without a new parameter anywhere.
TRAIN_ONLY_TEST_COLUMNS_KEY = "test_partition_columns"

# Fix wave 5 (KC10 Part 2 — DOI): the small-n instability advisory. The DOI
# gauntlet (250 rows, 300 features, 50 sealed rows) fired NOTHING anywhere —
# "no small-n instability screens at all (grep-confirmed)" and "no wide-tiny
# guidance (n_features > n_rows -> linear-first)". At check time no sealed
# partition exists yet, so the honest analog of "sealed support < 50 rows" is
# the whole labeled support: a fit partition under 50 rows cannot carve a 50-
# row holdout. Class support and the feature/row ratio are measured directly.
# Advisory only — warning/insight, NEVER blocking: small n is a fact to plan
# around, not a data defect. Same guard tier as every core screen: below 25
# rows the 4-20 row SOTA/swarm benchmark fixtures stay silent by convention
# (see the guard note at the top of this file).
_SMALL_N_MIN_ROWS = 25             # screen guard tier as usual (fixtures < 25 rows stay silent)
_SMALL_N_MIN_LABELED_ROWS = 50    # labeled rows below this: any sealed holdout is smaller still
_SMALL_N_MIN_CLASS_ROWS = 20      # any class below this: unstable per-class estimates
_SMALL_N_MAX_CLASSES = 100        # class-count cap: a regression target has no classes

#: A NUMERIC target needs this few distinct values to read as classes (the
#: profiler's categorical-outcome cardinality convention); string targets are
#: classes at any cardinality <= _SMALL_N_MAX_CLASSES (SF Crime's 39).
_SMALL_N_NUMERIC_CLASS_MAX = 12

# P1.3 (Round 7): the AUROC>0.95 critical screen is a heuristic (tool/blog
# conventions 0.90-0.95, no peer-reviewed basis — L15 F36); 0.85-0.95 is a
# REVIEW tier (info severity) that must be confirmed with a drop-the-feature
# ablation before it is stated as a finding (multiplicity / Gelman forking
# paths). The review tier reports EVERY band feature — a second borderline
# leak must not ride behind the first — and fires independently of the
# critical screen, so a 0.92 feature is still reported next to a 0.97 one.
_AUROC_REVIEW_DEVIATION = 0.35  # |AUROC-0.5| in [0.35, 0.45] -> review tier

# Wave 1 (Item 2): the in-loop target-encoding FINGERPRINT. A user-supplied
# column whose values equal the per-category label means of the screened
# partition (global target encoding) inflates naive CV — the classic Kaggle
# lore: target statistics computed outside the CV loop inflate CV (naive CV
# 0.846 recorded vs 0.733 true; TE is the worst leakage mechanism at +2.42 AUC
# in the 6-expert panel's evidence). The detection keys on the VALUE
# SIGNATURE, never on column names (a `_te` suffix alone proves nothing either
# way): feature X is constant within each level of some source column C and
# equal to that level's label mean within tolerance. Studio's own Encoder
# (entity-grouped out-of-fold, smoothed) does not carry the signature by
# construction and must stay silent (regression-tested).
_TE_FINGERPRINT_MIN_ROWS = 30      # aligned rows carrying target + feature + source
_TE_FINGERPRINT_MIN_CLASS_ROWS = 5  # same class guard as the AUROC screens
_TE_FINGERPRINT_MIN_LEVELS = 3     # 2-level encodings are the grouped screen's regime
_TE_FINGERPRINT_MAX_LEVELS = 500    # source categories cap; beyond this a column is surrogate-key territory
_TE_FINGERPRINT_TOLERANCE = 1e-4    # exact means match far tighter; covers 4-decimal rounding
_TE_FINGERPRINT_MATCH_SHARE = 0.95  # >=95% of aligned rows carry the level mean exactly
_TE_FINGERPRINT_MAX_COLUMNS = 128   # width guard per candidate role, profile order (deterministic)

# Wave 2 (Item 3): the PetFinder answer-smuggling signature (R4 security
# review, item 4; Report 16 F7). Kaggle PetFinder competition: the winning
# team hashed scraped TARGET labels into an innocuous external dataset's ID
# column (hex digests) and decoded them in obfuscated code — a one-way
# encoding of the answer that sails through every identifier screen as an
# ordinary key. The screen keys on the VALUE signature of an identifier-role
# column: ~100% unique, fixed-length, pure hex (or base64 charset) WITHOUT
# separators — the standard digest serialisations (md5/sha1/sha256/sha512 as
# 32/40/64/128 hex chars, or their padded base64 forms of 24/28/44/88 chars).
# Explicit non-targets (regression-tested): dashed UUIDs (36 chars with '-'
# separators — the legitimate serialisation), pure-decimal ids (Snowflake
# style: no hex letters, lengths outside the digest sets), and repeated
# categorical codes (not ~100% unique). WARNING severity, never blocking.
_HASH_ID_MIN_ROWS = 25            # same guard tier as the entity/duplicate screens
_HASH_ID_UNIQUE_SHARE = 0.98      # ~100% unique: digest ids are unique by construction
_HASH_HEX_LENGTHS = frozenset({32, 40, 64, 128})  # md5 / sha1 / sha256 / sha512 hex digests
_HASH_B64_LENGTHS = frozenset({24, 28, 44, 88})    # padded base64 of the same digests
_HASH_HEX_LETTER_SHARE = 0.95      # >=95% of values carry a hex letter; pure-decimal ids stay out
_HASH_RE = re.compile(r"^[0-9a-fA-F]+$")
_HASH_B64_RE = re.compile(r"^[A-Za-z0-9+/]+={1,2}$")


def _select_target_columns(profile: DatasetProfile) -> list[str]:
    """Target columns for the core screens, disambiguated (Round 5, P0-4).

    Preference order:
      1. ``profile.metadata['resolved_target']`` — the profiler's name-token +
         value-evidence disambiguation (explicit caller metadata always wins
         there). Domain engines should publish/consume this key.
      2. ``profile.metadata['target_candidates']`` — ranked surviving candidates.
      3. DEPRECATED: the name-only ``target`` semantic tag. This path exists
         only for profiles built without the profiler (hand-constructed
         DatasetProfiles, pre-Round-5 serialized payloads). It is the exact
         mechanism that let banking 'default' and HR 'Hit target' features
         hijack real datasets; do not build new consumers on it — read
         ``metadata['resolved_target']`` instead.
    """
    meta = profile.metadata or {}
    known = {c.name for c in profile.columns}

    resolved = meta.get("resolved_target")
    if isinstance(resolved, str) and resolved in known:
        return [resolved]

    candidates = meta.get("target_candidates")
    if isinstance(candidates, list):
        ordered = [c for c in candidates if isinstance(c, str) and c in known]
        if ordered:
            return ordered

    return [c.name for c in profile.columns if "target" in c.semantic_tags]


def _extract_numeric_series(
    col_name: str,
    rows: list[dict[str, Any]],
    allow_binary_encoding: bool = False,
) -> list[tuple[int, float]]:
    """Extract (row_index, float_value) pairs for a column from sample_rows.

    Wave 3 (KC6 §3.2, fix 1): with ``allow_binary_encoding`` (the target-screen
    path), ANY two-valued column is encoded onto 0/1 via
    ``_binary_target_levels`` — sorted level order with the yes/no vocabulary
    as an orientation hint only — so a 's'/'b' Higgs-style string label, a
    {1, 2} integer label or a bool label all enter the numeric series map and
    the AUROC / collinearity-vs-target / TE-fingerprint / imbalance screens all
    run. Multi-valued (regression) targets keep the numeric-parse path exactly
    as before.
    """
    levels: dict[Any, float] | None = None
    if allow_binary_encoding:
        levels = _binary_target_levels(col_name, rows)
    out: list[tuple[int, float]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        raw = row.get(col_name)
        if levels is not None:
            try:
                encoded = levels.get(raw)
            except TypeError:  # unhashable cell value: not a binary level
                encoded = None
            if encoded is not None:
                out.append((idx, encoded))
                continue
        val = parse_dirty_numeric(raw)
        if val is not None:
            out.append((idx, val))
        elif allow_binary_encoding and isinstance(raw, (str, bool)):
            if isinstance(raw, bool):
                out.append((idx, 1.0 if raw else 0.0))
            else:
                s = raw.strip().lower()
                if s in _BINARY_POSITIVE:
                    out.append((idx, 1.0))
                elif s in _BINARY_NEGATIVE:
                    out.append((idx, 0.0))
    return out


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    # Use explicit products instead of `** 2`: float `**` raises OverflowError on
    # extreme magnitudes while multiplication degrades gracefully to +-inf.
    den_x = 0.0
    for x in xs:
        dx = x - mean_x
        den_x += dx * dx
    den_y = 0.0
    for y in ys:
        dy = y - mean_y
        den_y += dy * dy
    if den_x <= 1e-12 or den_y <= 1e-12 or not math.isfinite(den_x) or not math.isfinite(den_y):
        return None
    r = num / math.sqrt(den_x * den_y)
    if not math.isfinite(r):
        return None
    return max(-1.0, min(1.0, r))


def _rank_vector(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda iv: iv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson_corr(_rank_vector(xs), _rank_vector(ys))


_GROUPED_MIN_ROWS = 200     # grouped screen: enough rows that per-group rates are stable
_GROUPED_MIN_GROUP = 30     # a bin/level needs this many rows to carry its own rate
_GROUPED_MAX_LEVELS = 20    # more levels would let in-sample rates overfit (ids, free text)


def _quantile_bins(values: list[float], bins: int = 10) -> list[int]:
    """Decile bin index per value (ties share a bin)."""
    ordered = sorted(values)
    cuts = [ordered[int(len(ordered) * k / bins)] for k in range(1, bins)]
    return [sum(1 for cut in cuts if value > cut) for value in values]


def _grouped_auroc(keys: list[Any], ys: list[float]) -> float | None:
    """AUROC of the in-sample label rate of each row's group; small groups get the global rate."""
    totals: dict[Any, list[float]] = {}
    for key, y in zip(keys, ys):
        bucket = totals.setdefault(key, [0.0, 0.0])
        bucket[0] += 1
        bucket[1] += 1.0 if y > 0.5 else 0.0
    usable = {key: pos / n for key, (n, pos) in totals.items() if n >= _GROUPED_MIN_GROUP}
    if len(usable) < 2:
        return None
    overall = sum(1.0 for y in ys if y > 0.5) / len(ys)
    return _mann_whitney_auroc([usable.get(key, overall) for key in keys], ys)


def _mann_whitney_auroc(xs: list[float], ys: list[float]) -> float | None:
    """Rank-based single-feature AUROC vs a 0/1 target (Mann-Whitney U, tie-aware).

    AUROC = U1 / (n_pos * n_neg) where U1 = R_pos - n_pos*(n_pos+1)/2 and R_pos is
    the sum of tie-averaged ranks of the positive-class feature values. Pure
    Python (no scipy); returns None when either class is empty.
    """
    n_pos = sum(1.0 for y in ys if y > 0.5)
    n_neg = len(ys) - n_pos
    if n_pos < 1.0 or n_neg < 1.0:
        return None
    ranks = _rank_vector(xs)
    pos_rank_sum = sum(r for r, y in zip(ranks, ys) if y > 0.5)
    u1 = pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0
    return u1 / (n_pos * n_neg)


def _column_name_is_entity_like(column_name: str) -> bool:
    """Entity-ish NAME evidence: the '_id'/'id' token family or an entity noun.

    ``subject``/``customer``/``patient``/``user``/``device``/``unit`` are matched
    against the canonical token (CustomerID / customer_id / CUSTOMERID all hit);
    the ``id`` family matches the profiler's token set (patient_id, sk_id_curr,
    UserId) or a canonical name ending in 'id' (uid, guid, customerid). Name
    evidence alone is NOT sufficient — callers also require the identifier tag
    AND repeated values, which keeps 'unit_price' (monetary) and 'paid' columns
    out even though their names graze the pattern.
    """
    canonical = canonical_token(column_name)
    if "id" in _tokenize_column_name(column_name) or canonical.endswith("id"):
        return True
    return any(word in canonical for word in _ENTITY_COMPOUND_WORDS)


def detect_entity_panel_columns(
    profile: DatasetProfile,
    sample_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect entity-like identifier columns whose values repeat across rows (P1.1).

    An entity panel column = identifier-tagged (dtype OR semantic tag) AND
    entity-like name AND a real panel shape: at least
    ``_ENTITY_MIN_DISTINCT_ENTITIES`` distinct entities and at least
    ``_ENTITY_MIN_ROWS_PER_ENTITY`` rows per entity on the actual sample rows
    (wave 3, KC7 §5 finding 4 — vendor_id with 2 values is a stratum, not an
    entity panel). Unique-per-row surrogate keys (transaction_id) and constant
    columns are excluded; the resolved target column is never treated as an
    entity key.

    ONE shared rule for two consumers: the ``core_stat_entity_panel_split_risk``
    finding (this module) and the /verify split-procedure claim check
    (services/orchestrator_service/verification.py) — so a harness finding and a
    verify rejection can never disagree about what counts as an entity panel.

    Returns per-column records (column, rows, entities, rows_per_entity,
    duplicate_entity_overlap_share — the share of rows that are repeat
    observations of an already-seen entity, the entity analogue of the duplicate
    row ratio), sorted by rows_per_entity desc then column name — deterministic.
    """
    rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
    if len(rows) < _ENTITY_MIN_ROWS:
        return []
    target_names = set(_select_target_columns(profile))
    records: list[dict[str, Any]] = []
    for col in profile.columns:
        if col.name in target_names:
            continue
        is_identifier = col.dtype == "identifier" or "identifier" in col.semantic_tags
        if not is_identifier or not _column_name_is_entity_like(col.name):
            continue
        values: list[Any] = []
        for r in rows:
            v = r.get(col.name)
            if v is None:
                continue
            if isinstance(v, float) and math.isnan(v):
                continue
            values.append(v)
        n = len(values)
        if n < _ENTITY_MIN_ROWS:
            continue
        counts: Counter[Any] = Counter()
        for v in values:
            try:
                counts[v] += 1
            except TypeError:  # unhashable cell values fall back to repr keys
                counts[repr(v)] += 1
        n_distinct = len(counts)
        if n_distinct < 2:
            continue  # constant column: degenerate, not an entity key
        rows_per_entity = n / n_distinct
        # Fix wave 3 (KC7 §5 finding 4): low-cardinality columns don't get
        # entity advice. vendor_id with 2 values over 30 rows repeats (15.0
        # rows per "entity") and cleared the old >1.0 bar — but "group by
        # vendor_id" is degenerate advice, not panel risk. One shared rule
        # for the finding and /verify, so both flip together.
        if n_distinct < _ENTITY_MIN_DISTINCT_ENTITIES:
            continue  # a 2-4-value flag is a stratum, not an entity panel
        if rows_per_entity < _ENTITY_MIN_ROWS_PER_ENTITY:
            continue  # barely-repeated column: near-unique, never a panel
        records.append(
            {
                "column": col.name,
                "rows": n,
                "entities": n_distinct,
                "rows_per_entity": round(rows_per_entity, 4),
                "duplicate_entity_overlap_share": round((n - n_distinct) / n, 4),
            }
        )
    records.sort(key=lambda rec: (-rec["rows_per_entity"], rec["column"]))
    return records


def detect_in_loop_target_encodings(
    profile: DatasetProfile,
    sample_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect columns whose values fingerprint as in-loop target encodings (Wave 1).

    The fingerprint is a VALUE signature, never a name: feature ``X`` fires when
    it is constant within each level of some source column ``C`` and equal to that
    level's label mean within ``_TE_FINGERPRINT_TOLERANCE`` on the screened
    partition — i.e. the column was target-encoded on the very rows being scored
    (a global groupby-target mean computed outside the CV loop). Out-of-fold
    encodings (the platform Encoder's construction) do not match: each row's value
    excludes its own fold, so the equality fails on rare categories by orders of
    magnitude more than the tolerance.

    ONE shared rule for two consumers (the ``core_stat_target_leakage_te_fingerprint``
    finding in this module and the trainer's train-partition exclusion screen), so
    a harness finding and a training exclusion can never disagree about what
    counts as an in-loop encoding. Each consumer computes the level means on the
    partition IT screens: the harness on the rows it was handed, the trainer on
    the manifest train partition (fit + inner validation — exactly the rows whose
    labels a global encoding bakes into the inner CV).

    Returns per-target offender records
    (target, feature, encoded_from, source_levels, aligned_rows, matched_rows,
    match_share, screen), sorted by match share desc then names — deterministic.
    """
    rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
    if len(rows) < _TE_FINGERPRINT_MIN_ROWS:
        return []
    target_names = set(_select_target_columns(profile))
    if not target_names:
        return []
    records: list[dict[str, Any]] = []
    for t_col in sorted(target_names):
        t_map = dict(_extract_numeric_series(t_col, rows, allow_binary_encoding=True))
        if not t_map or len(set(t_map.values())) > 2:
            continue  # the fingerprint is a binary-label screen
        n_pos = sum(1 for v in t_map.values() if v > 0.5)
        n_neg = len(t_map) - n_pos
        if (
            len(t_map) < _TE_FINGERPRINT_MIN_ROWS
            or n_pos < _TE_FINGERPRINT_MIN_CLASS_ROWS
            or n_neg < _TE_FINGERPRINT_MIN_CLASS_ROWS
        ):
            continue
        # Feature candidates: numeric-ish series with >=2 distinct values.
        x_candidates: list[tuple[str, dict[int, float], int]] = []
        for col in profile.columns:
            if col.name in target_names or _column_is_phi(col.name):
                continue
            f_map = dict(_extract_numeric_series(col.name, rows))
            if len(f_map) < _TE_FINGERPRINT_MIN_ROWS:
                continue
            distinct = len(set(f_map.values()))
            if distinct < 2:
                continue  # a constant column cannot carry per-level means that differ
            x_candidates.append((col.name, f_map, distinct))
            if len(x_candidates) >= _TE_FINGERPRINT_MAX_COLUMNS:
                break
        if not x_candidates:
            continue
        # Source candidates: any column with 3..500 non-null levels over the
        # target-aligned rows, short of one-level-per-row (surrogate keys).
        sources_examined = 0
        for col in profile.columns:
            if col.name in target_names or _column_is_phi(col.name):
                continue
            sources_examined += 1
            if sources_examined > _TE_FINGERPRINT_MAX_COLUMNS:
                break  # width guard: bound the source candidates per target
            if col.unique_count and col.unique_count > _TE_FINGERPRINT_MAX_LEVELS:
                continue  # cheap width guard before the per-column value pass
            values: dict[int, str] = {}
            for i in t_map:
                if i >= len(rows):
                    continue
                raw = rows[i].get(col.name)
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    continue
                text = str(raw).strip()
                if text:
                    values[i] = text
            n_levels = len(set(values.values()))
            if (
                n_levels < _TE_FINGERPRINT_MIN_LEVELS
                or n_levels > _TE_FINGERPRINT_MAX_LEVELS
                or n_levels >= len(values)
            ):
                continue
            level_stats: dict[str, list[float]] = {}
            for i, level in values.items():
                bucket = level_stats.setdefault(level, [0.0, 0.0])
                bucket[0] += 1
                bucket[1] += 1.0 if t_map[i] > 0.5 else 0.0
            means = {level: pos / n for level, (n, pos) in level_stats.items()}
            for name, f_map, distinct in x_candidates:
                if name == col.name:
                    continue
                # Necessary condition: X constant within C means X can have at
                # most one value per level plus the tolerated mismatch values.
                max_miss = max(2, math.ceil((1 - _TE_FINGERPRINT_MATCH_SHARE) * len(f_map)))
                if distinct > n_levels + max_miss:
                    continue
                aligned = matched = misses = 0
                matched_levels: set[str] = set()
                for i, x in f_map.items():
                    if i not in values:
                        continue
                    aligned += 1
                    if abs(x - means[values[i]]) <= _TE_FINGERPRINT_TOLERANCE:
                        matched += 1
                        matched_levels.add(values[i])
                    else:
                        misses += 1
                        if misses > max_miss:
                            break  # hopeless pair; a passing pair never exceeds this budget
                if (
                    aligned >= _TE_FINGERPRINT_MIN_ROWS
                    and matched >= _TE_FINGERPRINT_MATCH_SHARE * aligned
                    and len(matched_levels) >= _TE_FINGERPRINT_MIN_LEVELS
                ):
                    records.append(
                        {
                            "target": t_col,
                            "feature": name,
                            "encoded_from": col.name,
                            "source_levels": n_levels,
                            "aligned_rows": aligned,
                            "matched_rows": matched,
                            "match_share": round(matched / aligned, 4),
                            "screen": "te_fingerprint",
                        }
                    )
    records.sort(key=lambda rec: (-rec["match_share"], rec["feature"], rec["encoded_from"]))
    return records


def detect_hash_shaped_identifier_columns(
    profile: DatasetProfile,
    sample_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect identifier columns whose values fingerprint as hash digests (Wave 2).

    The PetFinder answer-smuggling case (R4 security review item 4; Report 16
    F7): a winning team hashed scraped target labels into an innocuous external
    dataset's ID column and decoded them in obfuscated code. Nothing content-
    fingerprinted that shape — a hex-digest ID column sails through ingest as
    an ordinary ``identifier`` (or, for digests longer than the profiler's
    45-char narrative-text cutoff, as ``text`` — that blind spot is exactly
    why the role test below admits text-typed columns whose FULL value
    signature matches). The screen fires ONLY on the VALUE signature: ~100%
    unique, fixed-length, pure hex (or base64 charset) WITHOUT separators —
    the standard digest serialisations:

      * hex digests: 32 (md5, uuid4().hex), 40 (sha1 / git), 64 (sha256),
        128 (sha512) hex characters;
      * base64 digests: the same digests base64-encoded with '=' padding,
        24/28/44/88 characters (how ``base64.b64encode(hashlib...digest())``
        serialises them).

    Explicit NON-targets (regression-tested): UUIDs with dashes (36 chars with
    '-' separators — the legitimate serialisation), Snowflake-style decimal
    ids (pure digits carry no hex letters), categorical codes (not ~100%
    unique), and everything with a separator ('PAT-1001'-style ids). Never
    blocking: the finding is a WARNING advising provenance checking of the
    external file, not an ingest failure.

    Returns per-column records (column, dtype, rows, distinct, unique_share,
    digest_length, encoding), sorted by column name — deterministic.
    """
    rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
    if len(rows) < _HASH_ID_MIN_ROWS:
        return []
    target_names = set(_select_target_columns(profile))
    records: list[dict[str, Any]] = []
    for col in profile.columns:
        if col.name in target_names:
            continue
        # Identifier ROLE, not just identifier dtype: dtype-identifier columns
        # are the classic case; text-typed columns are admitted because the
        # profiler's avg_len>45 narrative-text heuristic re-types long digests
        # (sha256 = 64 chars) as text, which is precisely the sails-through
        # gap this screen closes. Numeric/boolean/datetime roles never match
        # the charset tests below anyway.
        is_identifier = col.dtype == "identifier" or "identifier" in col.semantic_tags
        if not (is_identifier or col.dtype == "text"):
            continue
        values: list[str] = []
        for r in rows:
            raw = r.get(col.name)
            if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                continue
            text = str(raw).strip()
            if text:
                values.append(text)
        n = len(values)
        if n < _HASH_ID_MIN_ROWS:
            continue
        n_distinct = len(set(values))
        if n_distinct < 2 or n_distinct / n < _HASH_ID_UNIQUE_SHARE:
            continue  # repeated values: an entity key or a categorical code, not a digest
        lengths = {len(v) for v in values}
        if len(lengths) != 1:
            continue  # digests are fixed-length by construction
        length = lengths.pop()
        encoding: str | None = None
        if length in _HASH_HEX_LENGTHS and all(_HASH_RE.match(v) for v in values):
            with_letter = sum(1 for v in values if any(c in "abcdefABCDEF" for c in v))
            if with_letter / n >= _HASH_HEX_LETTER_SHARE:
                encoding = "hex"
        elif (
            length in _HASH_B64_LENGTHS
            and all(v.endswith("=") and _HASH_B64_RE.match(v) for v in values)
        ):
            # '=' padding on every value is how base64.b64encode serialises a
            # digest; unpadded base64 is indistinguishable from mixed-case
            # alphanumeric ids and is deliberately not flagged.
            encoding = "base64"
        if encoding is None:
            continue
        records.append(
            {
                "column": col.name,
                "dtype": col.dtype,
                "rows": n,
                "distinct": n_distinct,
                "unique_share": round(n_distinct / n, 4),
                "digest_length": length,
                "encoding": encoding,
            }
        )
    records.sort(key=lambda rec: rec["column"])
    return records


def _numeric_column_looks_continuous(values: list[float]) -> bool:
    """Continuous-looking stats for the numeric sentinel-value screen.

    A defaulted measurement hides among fractional magnitudes (999.99) or a
    genuine spread of distinct values; a short run of small integers is a
    categorical code wearing a numeric dtype, not a measurement, and the
    identifier/status role tests have already excluded those columns by name.
    """
    if any(abs(value - round(value)) > 1e-12 for value in values):
        return True
    return len(set(values)) > 5


def _median(values: list[float]) -> float | None:
    """Deterministic median (even n averages the two middle values)."""
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


# Competition fix wave 1 (KC1 Ames reality check): bounded ordinal/count
# integer scales. A dominant small-integer value on such a column is an
# ordinal MODE, not a defaulted sentinel — KC1 measured the false positives
# the unbounded rule produced on the Ames quality/room scales ("OverallCond=5
# (56%), BedroomAbvGr=3 (55%) are ordinal modes, not sentinels"), while every
# true sentinel family the screens exist for sits far outside any bounded
# scale: HPSA-style 999.99 defaults are non-integers, the GMSC 96/98
# delinquency markers span 0-98 (range >> any ordinal scale, KC2 verified the
# family fires by name), and capped magnitudes (999, 1.2T) sit orders above
# the real support. Observed ordinal/count spans stay well under the bar:
# Ames quality scales 1-10, room counts 0-14, GMSC dependents 0-20.
_ORDINAL_MAX_RANGE = 25


def _bounded_integer_scale(values: list[float]) -> bool:
    """Every value is an integer and the full range is ordinal-scale small.

    One shared rule for the numeric sentinel screen's ordinal-mode exclusion
    and the extreme-point screen's ordinal skip, so the two screens can never
    disagree about what counts as a bounded scale (KC1: the sentinel FPs on
    OverallCond=5 / BedroomAbvGr=3 are exactly the modes such screens must
    not flag, while 999.99 and 96/98-style markers must keep firing — those
    fail the all-integer or range test by construction).
    """
    if not values:
        return False
    if any(abs(value - round(value)) > 1e-9 for value in values):
        return False
    return max(values) - min(values) <= _ORDINAL_MAX_RANGE


def _zero_sentinel_semantic_prior(col_name: str) -> bool:
    """True when the column's name tokens mark a semantic-prior column on
    which a 0-dominant value is a sentinel candidate (fix wave 10 batch B,
    KC16: year/date, gps/lat/long, population/count/amount). Whole-token
    match via the shared profiler tokenizer — ``construction_year`` -> year,
    ``gps_height`` -> gps, ``population`` -> population; ``ps_car_12`` and
    Porto's other ps_* columns match nothing."""
    return bool(_tokenize_column_name(col_name) & _ZERO_SENTINEL_NAME_TOKENS)


# Fix wave 3 (KC7 §5 finding 2, fix 4): epoch-seconds parser for the
# target-identity datetime screen. Naive datetimes are measured against a
# FIXED epoch reference (never the local timezone) so correlations — and the
# pairwise differences, where any constant offset cancels — are byte-stable
# across machines. The strptime fallbacks cover the slash-date shapes the
# profiler's _is_datetime_value admits but fromisoformat rejects.
_DT_EPOCH = datetime(1970, 1, 1)
_DT_STRPTIME_FORMATS: tuple[str, ...] = (
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y",
    "%Y-%m-%d %H:%M",
)


def _parse_datetime_epoch(raw: Any) -> float | None:
    """Parse a datetime-ish raw value to epoch seconds, or None.

    Accepts datetime/date objects and the ISO 8601 / slash-date strings the
    profiler types as ``datetime``; everything else (including partial dates
    like '1749-01' that carry no intraday signal) returns None.
    """
    if isinstance(raw, datetime):
        if raw.tzinfo is not None:
            return raw.timestamp()
        return (raw - _DT_EPOCH).total_seconds()
    if isinstance(raw, date):
        return (datetime(raw.year, raw.month, raw.day) - _DT_EPOCH).total_seconds()
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(s)
    except ValueError:
        for fmt in _DT_STRPTIME_FORMATS:
            try:
                parsed = datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is not None:
        return parsed.timestamp()
    return (parsed - _DT_EPOCH).total_seconds()


def compute_sota_statistical_findings(
    profile: DatasetProfile,
    sample_rows: list[dict[str, Any]] | None = None,
) -> list[DomainFinding]:
    """Compute universal SOTA statistical, distributional, collinearity, and entropy findings on sample_rows."""
    rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
    findings: list[DomainFinding] = []

    if not profile.columns and not rows:
        return findings

    # Identify candidate numeric and target columns.
    # P0-4: targets come from the profiler's disambiguated resolution (see
    # _select_target_columns); the raw name-only 'target' tag is a deprecated
    # fallback that previously let feature columns hijack these screens.
    numeric_col_names = {
        c.name
        for c in profile.columns
        if c.dtype == "numeric"
        or "monetary" in c.semantic_tags
        or "rate_or_ratio" in c.semantic_tags
        or "balance" in c.semantic_tags
    }
    target_col_names = _select_target_columns(profile)

    # Map each column to its indexed numeric series
    series_map: dict[str, dict[int, float]] = {}
    for col in profile.columns:
        is_target = col.name in target_col_names
        if _column_is_phi(col.name) and not is_target:
            continue  # stats on an identifier column (mean of one phone number) leak it
        if col.name in numeric_col_names or is_target:
            pairs = _extract_numeric_series(col.name, rows, allow_binary_encoding=is_target)
            if pairs:
                series_map[col.name] = dict(pairs)

    # 1. Cross-Feature Collinearity & Target Correlation / Leakage Scanner
    if series_map:
        col_list = list(series_map.keys())
        max_target_corr = 0.0
        max_target_pair: tuple[str, str] | None = None
        max_target_spearman = 0.0
        leakage_suspects: list[str] = []

        for t_col in target_col_names:
            if t_col not in series_map:
                continue
            t_map = series_map[t_col]
            for f_col in col_list:
                if f_col == t_col:
                    continue
                f_map = series_map[f_col]
                common_idx = [i for i in t_map if i in f_map]
                if len(common_idx) >= 2:
                    xs = [f_map[i] for i in common_idx]
                    ys = [t_map[i] for i in common_idx]
                    r = _pearson_corr(xs, ys)
                    rho = _spearman_corr(xs, ys) or 0.0
                    if r is not None:
                        if abs(r) > abs(max_target_corr):
                            max_target_corr = round(r, 4)
                            max_target_spearman = round(rho, 4)
                            max_target_pair = (f_col, t_col)
                        if abs(r) > 0.92 and len(common_idx) >= 3:
                            leakage_suspects.append(f"{f_col} (r={r:.3f})")

        max_collinear_r = 0.0
        max_collinear_pair: tuple[str, str] | None = None
        collinear_pairs: list[str] = []
        non_target_cols = [c for c in col_list if c not in target_col_names]
        # This advisory screen is quadratic. Bound it on wide tables while
        # retaining all available columns in the target leakage scan above.
        pairwise_column_limit = 96
        pairwise_cols = non_target_cols
        if len(non_target_cols) > pairwise_column_limit:
            pairwise_cols = [
                non_target_cols[i * (len(non_target_cols) - 1) // (pairwise_column_limit - 1)]
                for i in range(pairwise_column_limit)
            ]
        for i in range(len(pairwise_cols)):
            for j in range(i + 1, len(pairwise_cols)):
                c1, c2 = pairwise_cols[i], pairwise_cols[j]
                m1, m2 = series_map[c1], series_map[c2]
                common_idx = [k for k in m1 if k in m2]
                if len(common_idx) >= 2:
                    xs = [m1[k] for k in common_idx]
                    ys = [m2[k] for k in common_idx]
                    r = _pearson_corr(xs, ys)
                    if r is not None:
                        if abs(r) > abs(max_collinear_r):
                            max_collinear_r = round(r, 4)
                            max_collinear_pair = (c1, c2)
                        if abs(r) > 0.95 and len(common_idx) >= 3:
                            collinear_pairs.append(f"{c1}<->{c2} (r={r:.3f})")

        affected = []
        if max_target_pair:
            affected.extend(list(max_target_pair))
        if max_collinear_pair:
            for c in max_collinear_pair:
                if c not in affected:
                    affected.append(c)
        if not affected:
            affected = col_list[:4]

        severity = "warning" if (leakage_suspects or collinear_pairs) else "insight"
        findings.append(
            DomainFinding(
                finding_id="sota_stat_collinearity_and_target_leakage",
                title="SOTA Cross-Feature Collinearity & Target Correlation / Leakage Scan",
                severity=severity,
                metric_name="max_feature_correlations",
                metric_value={
                    "numeric_features_evaluated": len(col_list),
                    "collinearity_columns_evaluated": len(pairwise_cols),
                    "collinearity_columns_available": len(non_target_cols),
                    "top_feature_target_pair": (
                        f"{max_target_pair[0]} -> {max_target_pair[1]}" if max_target_pair else None
                    ),
                    "max_target_pearson_r": max_target_corr,
                    "max_target_spearman_rho": max_target_spearman,
                    "top_feature_collinear_pair": (
                        f"{max_collinear_pair[0]} <-> {max_collinear_pair[1]}" if max_collinear_pair else None
                    ),
                    "max_inter_feature_pearson_r": max_collinear_r,
                    "collinear_pairs_gt_095": collinear_pairs[:5],
                    "target_leakage_suspects_gt_092": leakage_suspects[:5],
                },
                interpretation=(
                    f"Evaluated {len(col_list)} quantitative series: max feature-target Pearson r={max_target_corr:.4f} "
                    f"(Spearman rho={max_target_spearman:.4f}). Max inter-feature collinearity "
                    f"r={max_collinear_r:.4f} across {len(pairwise_cols)} of {len(non_target_cols)} columns."
                ),
                recommended_action=(
                    "Audit near-perfect target correlations (|r|>0.92) for post-outcome target leakage and prune or orthogonalize collinear pairs (|r|>0.95) via VIF / L1 regularization."
                    if (leakage_suspects or collinear_pairs)
                    else "Retain orthogonal feature set and monitor out-of-fold Spearman rank stability across validation folds."
                ),
                affected_columns=affected[:5],
            )
        )

    # 2. Parametric & Non-Parametric Distribution Skewness, Kurtosis & Transform Recommender
    if series_map:
        col_stats: dict[str, dict[str, float]] = {}
        transform_candidates: list[str] = []
        # Competition fix wave 1 (KC1): the pinned regression/monetary target
        # joins the transform audit as a first-class recommendation, not just
        # another row in the moments table. KC1 measured the gap: the audit
        # "recommends log1p/Box-Cox for features - LotArea (skew 12.20),
        # LotFrontage 2.16, MasVnrArea 2.67... SalePrice never listed", while
        # the log target is "the one transform that defines this competition"
        # (SalePrice skew 1.8829 -> 0.1213 after log; winners log1p the target
        # because "by training models to predict log y under squared error we
        # optimize the square of the competition metric directly", d2l.ai).
        # The recommendation points at the registered log_transform action and
        # carries KC1's pairing caution: applying it is only safe with a
        # regression pool that can fit the transformed target — measured both
        # directions, log target + the old gradient-descent-only pool = 0.4242
        # (naive-fallback catastrophe), log target + the regularized linear_cv
        # candidate landing in this same release = the winning move.
        target_transform_entries: list[dict[str, Any]] = []
        for col_name, idx_map in series_map.items():
            if col_name in target_col_names and len(set(idx_map.values())) <= 2:
                continue
            vals = sorted(idx_map.values())
            n = len(vals)
            if n == 0:
                continue
            mean_v = sum(vals) / n
            median_v = vals[n // 2] if n % 2 == 1 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
            q25 = vals[max(0, int(0.25 * (n - 1)))]
            q75 = vals[min(n - 1, int(0.75 * (n - 1)))]
            iqr = q75 - q25
            if n > 1:
                var_v = 0.0
                for x in vals:
                    d = x - mean_v
                    var_v += d * d
                var_v /= n
            else:
                var_v = 0.0
            std_v = math.sqrt(var_v)
            if std_v > 1e-12 and n >= 3:
                # Multiplication chains instead of `** 3` / `** 4`: float `**` raises
                # OverflowError on extreme magnitudes; products degrade to +-inf safely.
                skew_acc = 0.0
                kurt_acc = 0.0
                for x in vals:
                    z = (x - mean_v) / std_v
                    z2 = z * z
                    skew_acc += z2 * z
                    kurt_acc += z2 * z2
                skew = skew_acc / n
                kurt = kurt_acc / n - 3.0
            else:
                skew = 0.0
                kurt = 0.0

            col_stats[col_name] = {
                "mean": round(mean_v, 4),
                "std": round(std_v, 4),
                "median": round(median_v, 4),
                "iqr": round(iqr, 4),
                "skewness": round(skew, 4),
                "excess_kurtosis": round(kurt, 4),
            }
            # Fix wave 5 (KC10 Part 2, DOI — the skew misfire): the transform
            # recommendation is gated by the skew threshold itself. The old
            # disjunction also fired on kurt > 2.5 or a dispersion clause
            # (mean > 0 and std > 1.5*|mean|) — a coefficient-of-variation
            # rule that explodes as the mean approaches 0: on the DOI run's
            # exact-N(0,1) columns (skew ~= 0, kurt ~= 0, mean ~= +-0.00x)
            # roughly HALF the 300 anonymous features were flagged for
            # transforms (any column with a tiny positive sample mean and
            # unit variance satisfies std > 1.5*|mean|). A column whose
            # |skew| is below the already-symmetric bar (1.2) never gets a
            # transform recommendation; the moments stay recorded in
            # col_stats either way. The KC1/KC4 pins (SalePrice skew 2.63,
            # zero-inflated count targets) all clear the skew bar by
            # construction and are unaffected.
            if abs(skew) > 1.2:
                transform_rec = "log1p / Box-Cox" if min(vals) >= 0 else "Yeo-Johnson"
                entry = f"{col_name} ({transform_rec}, skew={skew:.2f})"
                transform_candidates.append(entry)
                if col_name in target_col_names:
                    target_transform_entries.append(
                        {"target": col_name, "transform": transform_rec, "skewness": round(skew, 4)}
                    )

        # Target transform entries lead every displayed list: the target is
        # the one transform that changes the loss surface itself (KC1), so it
        # must never be truncated out of the [:5] display windows again.
        target_entry_set = {entry["target"] for entry in target_transform_entries}
        ordered_candidates = [c for c in transform_candidates if c.split(" (", 1)[0] in target_entry_set] + [
            c for c in transform_candidates if c.split(" (", 1)[0] not in target_entry_set
        ]
        target_recommendation = None
        if target_transform_entries:
            target_recommendation = {
                "targets": target_transform_entries,
                "registered_action": "log_transform",
                # Fix wave 4 (R11 §4.1 / §6 item 1, KC4 HHP 3.3): the note now
                # carries the offset clause. The label above said "log1p" while
                # the registered action was log(x) — KC4's trap verbatim: on a
                # zero-inflated target the followed advice nulls every
                # non-positive cell. The clause names the registered action's
                # offset parameter so the text and the action can no longer
                # disagree about which log is proposed.
                "note": (
                    "apply the registered log_transform prep action to the target (KC1 Ames: SalePrice skew "
                    "1.88 -> 0.12 after log) BEFORE splitting; safe with this release's regression pool - "
                    "the regularized linear_cv candidate fits the transformed target (measured 0.4242 "
                    "naive-fallback before the candidate existed vs ~0.15-0.18 with it). Match the "
                    "action's offset parameter to the target's support (KC4 HHP 3.3): offset=1 (log1p) "
                    "when the support contains zeros - log1p preserves them, while plain log(x) "
                    "(offset=0) nulls every non-positive cell (KC4's 84.52%-zero DaysInHospital went "
                    "84.52% null while check stayed green) - and offset=0 on strictly-positive "
                    "targets (KC1's SalePrice shape)"
                ),
            }
        if col_stats:
            affected_columns = list(col_stats.keys())
            for entry in target_transform_entries:  # target first, deduped
                if entry["target"] in affected_columns:
                    affected_columns.remove(entry["target"])
                affected_columns.insert(0, entry["target"])
            findings.append(
                DomainFinding(
                    finding_id="sota_stat_distribution_skew_and_transforms",
                    title="SOTA Parametric/Non-Parametric Distribution Skewness & Transform Audit",
                    severity="warning" if transform_candidates else "insight",
                    metric_name="feature_distribution_moments",
                    metric_value={
                        "columns_profiled": len(col_stats),
                        "transform_recommended_columns": ordered_candidates[:5],
                        "target_transform_recommendation": target_recommendation,
                        "summary_moments": dict(list(col_stats.items())[:5]),
                    },
                    interpretation=(
                        f"Computed parametric (mean/std/skewness/kurtosis) and non-parametric (median/IQR) moments across "
                        f"{len(col_stats)} quantitative columns; {len(transform_candidates)} column(s) exhibit right-skew or heavy tail dispersion"
                        + (
                            f", including {len(target_transform_entries)} regression/monetary target(s) "
                            f"({', '.join(sorted(target_entry_set))}) - the target transform is the one that "
                            f"defines the loss surface (KC1: SalePrice skew 1.88 -> 0.12 after log)."
                            if target_transform_entries
                            else "."
                        )
                    ),
                    recommended_action=(
                        (
                            f"Apply the registered log_transform action to the skewed target(s) {sorted(target_entry_set)} "
                            f"before splitting, choosing the action's offset parameter to match each target's "
                            f"support (KC4 HHP 3.3): offset=1 (log1p) when the support contains zeros - "
                            f"log1p preserves them, while plain log(x) (offset=0) nulls every non-positive "
                            f"cell (KC4's 84.52%-zero DaysInHospital went 84.52% null while check stayed "
                            f"green) - and offset=0 on strictly-positive targets (KC1's SalePrice shape). "
                            f"(KC1's measured pairing caution: only with a regression pool that can fit "
                            f"the transformed target - the regularized linear candidate in this release; log target + a "
                            f"weak linear pool measured 0.4242, at naive level). "
                            if target_transform_entries
                            else ""
                        )
                        + (
                            f"Apply variance-stabilizing transforms ({'; '.join(ordered_candidates[:4])}) inside CV folds before linear/neural modeling."
                            if transform_candidates
                            else "Quantitative distributions are bounded; standard z-score or robust median/IQR scaling inside CV folds is sufficient."
                        )
                    ),
                    affected_columns=affected_columns[:5],
                )
            )

    # 3. Shannon Entropy, High-Cardinality ID & Zero-Variance Constant Feature Scanner
    if profile.columns:
        entropy_by_col: dict[str, float] = {}
        constant_cols: list[str] = []
        surrogate_id_cols: list[str] = []
        n_rows = max(len(rows), profile.row_count)

        for col in profile.columns:
            if rows:
                vals = [repr(r.get(col.name)) for r in rows if r.get(col.name) is not None]
                total_v = len(vals)
                if total_v > 1:
                    counts = Counter(vals)
                    raw_ent = -sum((c / total_v) * math.log2(c / total_v) for c in counts.values())
                    max_ent = math.log2(total_v)
                    norm_ent = round(raw_ent / max_ent, 4) if max_ent > 0 else 0.0
                else:
                    norm_ent = 0.0
            else:
                norm_ent = round(min(1.0, col.unique_count / max(1, n_rows)), 4)

            entropy_by_col[col.name] = norm_ent
            if n_rows > 1 and col.unique_count <= 1 and col.null_ratio < 1.0:
                constant_cols.append(col.name)
            if (
                n_rows >= 2
                and col.unique_count == n_rows
                and ("identifier" in col.semantic_tags or col.dtype == "identifier")
            ):
                surrogate_id_cols.append(col.name)

        findings.append(
            DomainFinding(
                finding_id="sota_stat_entropy_and_cardinality_audit",
                title="SOTA Shannon Information Entropy & Cardinality Structure Audit",
                severity="warning" if constant_cols else "insight",
                metric_name="normalized_shannon_entropy",
                metric_value={
                    "total_columns": len(profile.columns),
                    "zero_entropy_constant_columns": constant_cols,
                    "unique_key_identifier_columns": surrogate_id_cols,
                    "sample_normalized_entropies": dict(list(entropy_by_col.items())[:6]),
                },
                interpretation=(
                    f"Audited information entropy across {len(profile.columns)} columns: "
                    f"{len(constant_cols)} zero-entropy constant column(s) and {len(surrogate_id_cols)} unique entity/row identifier key(s) detected."
                ),
                recommended_action=(
                    f"Drop zero-variance constant columns {constant_cols} and isolate identifier keys {surrogate_id_cols} strictly for GroupKFold / entity joins."
                    if (constant_cols or surrogate_id_cols)
                    else "All profiled features carry non-trivial Shannon entropy; proceed with domain-guided feature engineering."
                ),
                affected_columns=(constant_cols + surrogate_id_cols)[:5] or [c.name for c in profile.columns[:4]],
            )
        )

    # 4. CORE: single-feature rank-AUROC target leakage screen (Mann-Whitney U).
    # Two severity tiers (P1.3, Round 7):
    #   * CRITICAL  |AUROC-0.5| > 0.45  (AUROC > 0.95 or < 0.05)  -> review trigger;
    #     labelled a HEURISTIC screen (convention, no peer-reviewed basis) that
    #     must be confirmed with a drop-the-feature ablation.
    #   * REVIEW    |AUROC-0.5| in [0.35, 0.45] (AUROC 0.85-0.95 / 0.05-0.15)
    #     -> info finding listing EVERY band offender (each with its AUROC),
    #     ablation confirmation required; fires independently of the critical
    #     tier.
    # Both carry the multiplicity ledger: the number of features screened k
    # (Gelman & Loken forking paths — a single-feature hit among k screened
    # comparisons is expected by chance at meaningful k).
    # Fires ONLY when >=30 aligned rows, >=5 rows in both classes, and the
    # feature has >=3 distinct values.
    if rows and target_col_names and series_map:
        auroc_offenders: list[dict[str, Any]] = []
        review_offenders: list[dict[str, Any]] = []
        for t_col in target_col_names:
            t_map = series_map.get(t_col)
            if not t_map:
                continue
            if len(set(t_map.values())) > 2:
                continue  # AUROC is a binary-label screen; a regression target has no classes
            n_pos = sum(1 for v in t_map.values() if v > 0.5)
            n_neg = len(t_map) - n_pos
            if (
                len(t_map) < _AUROC_MIN_TOTAL_ROWS
                or n_pos < _AUROC_MIN_CLASS_ROWS
                or n_neg < _AUROC_MIN_CLASS_ROWS
            ):
                continue
            screened = 0  # multiplicity ledger: features actually AUROC-tested
            leaking: list[dict[str, Any]] = []
            reviewing: list[dict[str, Any]] = []
            for f_col, f_map in series_map.items():
                if f_col in target_col_names:
                    continue
                common_idx = [i for i in t_map if i in f_map]
                if len(common_idx) < _AUROC_MIN_TOTAL_ROWS:
                    continue
                xs = [f_map[i] for i in common_idx]
                binary_feature = len(set(xs)) == 2
                # A 0/1 copy of the label (refund_flag, returned) is the classic leak, so binary
                # features are screened too, but only at a stricter near-identity bar.
                if len(set(xs)) < _AUROC_MIN_DISTINCT_VALUES and not binary_feature:
                    continue
                ys = [t_map[i] for i in common_idx]
                auroc = _mann_whitney_auroc(xs, ys)
                if auroc is None:
                    continue
                screened += 1
                dev = abs(auroc - 0.5)
                record = {
                    "target": t_col,
                    "feature": f_col,
                    "auroc": round(auroc, 4),
                    "direction": (
                        "high_feature_values_predict_positive_class"
                        if auroc > 0.5
                        else "low_feature_values_predict_positive_class"
                    ),
                    "rows_evaluated": len(common_idx),
                }
                # Every leaking feature is reported: a second leak must not hide behind the first.
                if binary_feature:
                    if dev > _AUROC_BINARY_MAX_DEVIATION:
                        leaking.append(record)
                    continue
                if dev > _AUROC_MAX_DEVIATION:
                    leaking.append(record)
                elif dev >= _AUROC_REVIEW_DEVIATION:
                    # Review tier: EVERY band offender is collected (not only the
                    # best one), so no borderline leak rides behind another.
                    reviewing.append(record)
            # Grouped screen: the label rate per value-bin (numeric) or per level (categorical),
            # scored by AUROC. Catches non-monotone and categorical leaks that rank-AUROC misses.
            flagged = {record["feature"] for record in leaking}
            candidates: list[tuple[str, dict[int, Any], bool]] = [
                (f_col, f_map, True) for f_col, f_map in series_map.items()
                if f_col not in target_col_names and f_col not in flagged
            ]
            for col in profile.columns:
                if (col.name in series_map or col.name in target_col_names or col.name in flagged
                        or _column_is_phi(col.name)):
                    continue
                values = {i: rows[i].get(col.name) for i in t_map if i < len(rows)}
                values = {i: str(v).strip() for i, v in values.items() if v not in (None, "")}
                if 2 <= len(set(values.values())) <= _GROUPED_MAX_LEVELS:
                    candidates.append((col.name, values, False))
            for f_col, f_map, numeric in candidates:
                common_idx = [i for i in t_map if i in f_map]
                if len(common_idx) < _GROUPED_MIN_ROWS:
                    continue
                keys = _quantile_bins([f_map[i] for i in common_idx]) if numeric else [f_map[i] for i in common_idx]
                ys = [t_map[i] for i in common_idx]
                auroc = _grouped_auroc(keys, ys)
                if auroc is None:
                    continue
                screened += 1
                if auroc - 0.5 > _AUROC_MAX_DEVIATION:
                    leaking.append({
                        "target": t_col, "feature": f_col, "auroc": round(auroc, 4),
                        "direction": "label_rate_differs_by_" + ("value_range" if numeric else "category"),
                        "rows_evaluated": len(common_idx), "screen": "grouped",
                    })
            for record in leaking:
                record["features_screened"] = screened
            auroc_offenders.extend(leaking)
            for record in reviewing:
                record["features_screened"] = screened
                record["tier"] = "review"
            review_offenders.extend(reviewing)

        if auroc_offenders:
            worst = max(auroc_offenders, key=lambda rec: abs(rec["auroc"] - 0.5))
            findings.append(
                DomainFinding(
                    finding_id="core_stat_target_leakage_auroc",
                    title="CORE Single-Feature AUROC Target Leakage Screen (Mann-Whitney U)",
                    severity="critical",
                    metric_name="leakage_auroc",
                    metric_value={
                        "top_offender": worst,
                        "all_offenders": sorted(
                            auroc_offenders, key=lambda rec: -abs(rec["auroc"] - 0.5)
                        ),
                        "deviation_threshold": _AUROC_MAX_DEVIATION,
                        "features_screened": worst["features_screened"],
                        "screen_basis": "heuristic screen (convention, no peer-reviewed basis)",
                    },
                    interpretation=(
                        f"{len(auroc_offenders)} feature(s) each alone separate a binary target; "
                        f"worst is '{worst['feature']}' on "
                        f"'{worst['target']}' with rank-AUROC {worst['auroc']:.4f} "
                        f"({worst['direction']}); a single feature this discriminative almost "
                        f"always indicates post-outcome leakage or target proxying. This is a "
                        f"heuristic screen (convention, no peer-reviewed basis) — confirm with a "
                        f"drop-the-feature ablation. Multiplicity ledger: {worst['features_screened']} "
                        f"feature(s) were screened for this target (Gelman forking paths) — a "
                        f"single-feature hit among k screened comparisons must survive the ablation "
                        f"before it is stated as a finding."
                    ),
                    recommended_action=(
                        f"Drop {sorted({rec['feature'] for rec in auroc_offenders})} "
                        f"(or benign-exclusion them from modeling) and "
                        f"re-baseline; audit its upstream collection timing — it is likely computed "
                        f"after the label exists. Confirm by refitting WITHOUT the feature "
                        f"(drop-the-feature ablation): if the headline metric collapses, the feature "
                        f"was carrying the leak."
                    ),
                    affected_columns=list(dict.fromkeys(
                        [rec["feature"] for rec in auroc_offenders]
                        + [rec["target"] for rec in auroc_offenders]
                    )),
                )
            )

        if review_offenders:
            # Worst offender leads the message; EVERY band offender is listed
            # (each with its AUROC) — the review tier must not collapse to a
            # single-best report while a second borderline leak rides along.
            review_offenders = sorted(
                review_offenders, key=lambda rec: -abs(rec["auroc"] - 0.5)
            )
            worst_review = review_offenders[0]
            findings.append(
                DomainFinding(
                    finding_id="core_stat_target_leakage_auroc_review",
                    title="CORE Single-Feature AUROC Review Tier (0.85-0.95)",
                    severity="info",
                    metric_name="leakage_auroc_review",
                    metric_value={
                        "top_offender": worst_review,
                        "all_offenders": review_offenders,
                        "offender_count": len(review_offenders),
                        "review_band": (
                            "0.85 <= AUROC <= 0.95 or 0.05 <= AUROC <= 0.15 "
                            f"(deviation in [{_AUROC_REVIEW_DEVIATION}, {_AUROC_MAX_DEVIATION}])"
                        ),
                        "features_screened": worst_review["features_screened"],
                        "screen_basis": "heuristic review tier (convention, no peer-reviewed basis)",
                    },
                    interpretation=(
                        f"{len(review_offenders)} feature(s) alone separate the binary target "
                        f"'{worst_review['target']}' in the 0.85-0.95 review band; worst is "
                        f"'{worst_review['feature']}' at rank-AUROC {worst_review['auroc']:.4f} — "
                        f"review tier (convention): too discriminative to ignore, below the "
                        f"critical screen. Multiplicity ledger: "
                        f"{worst_review['features_screened']} feature(s) were screened (Gelman "
                        f"forking paths) — a borderline single-feature hit among k screened "
                        f"comparisons is expected by chance at meaningful k. This is a "
                        f"heuristic screen (convention, no peer-reviewed basis) — confirm with a "
                        f"drop-the-feature ablation."
                    ),
                    recommended_action=(
                        f"Run drop-the-feature ablations on {sorted({rec['feature'] for rec in review_offenders})} "
                        f"(refit without each, compare headline metrics with an interval estimate) "
                        f"and audit their prediction-time availability before modeling; if an "
                        f"ablation collapses performance, treat that feature as leakage per the "
                        f"critical screen (core_stat_target_leakage_auroc)."
                    ),
                    affected_columns=list(dict.fromkeys(
                        [rec["feature"] for rec in review_offenders]
                        + [rec["target"] for rec in review_offenders]
                    )),
                )
            )

    # 4c. CORE: in-loop target-encoding fingerprint screen (Wave 1, Item 2).
    # A user-supplied column whose values equal the per-category label means of
    # the screened partition (a global groupby-target mean computed outside the
    # CV loop) inflates naive CV — Kaggle lore: target statistics computed
    # outside the CV loop inflate CV (naive CV 0.846 vs 0.733 true; the panel
    # rates TE the worst leakage mechanism at +2.42 AUC). The detection keys on
    # the VALUE SIGNATURE (constant within each source level + equal to that
    # level's label mean within tolerance), never on column names: a `_te`
    # suffix proves nothing either way, and an innocently-named column carrying
    # the signature is still an in-loop encoding. Out-of-fold encodings (the
    # platform Encoder's own construction) do not match by construction and
    # must stay silent — regression-tested.
    te_records = detect_in_loop_target_encodings(profile, rows)
    if te_records:
        worst_te = te_records[0]
        findings.append(
            DomainFinding(
                finding_id="core_stat_target_leakage_te_fingerprint",
                title="CORE In-Loop Target-Encoding Fingerprint (Global Target Means)",
                severity="critical",
                metric_name="te_fingerprint_match_share",
                metric_value={
                    "top_offender": worst_te,
                    "all_offenders": te_records,
                    "offender_count": len(te_records),
                    "tolerance": _TE_FINGERPRINT_TOLERANCE,
                    "match_share_threshold": _TE_FINGERPRINT_MATCH_SHARE,
                    "screen_basis": (
                        "value signature (not column names): feature constant within each source "
                        "level and equal to that level's label mean on the screened partition"
                    ),
                },
                interpretation=(
                    f"{len(te_records)} feature(s) carry the in-loop target-encoding fingerprint: "
                    f"'{worst_te['feature']}' equals the per-level label mean of "
                    f"'{worst_te['encoded_from']}' on this partition for "
                    f"{worst_te['matched_rows']} of {worst_te['aligned_rows']} aligned rows "
                    f"({worst_te['match_share']:.1%} match at tolerance {_TE_FINGERPRINT_TOLERANCE:g}) — "
                    f"a target statistic computed outside the CV loop (global target encoding). "
                    f"Such columns inflate naive CV (0.846 recorded vs 0.733 true in the panel's "
                    f"evidence; TE is the worst leakage mechanism at +2.42 AUC). Out-of-fold "
                    f"encodings do not carry this signature."
                ),
                recommended_action=(
                    f"Exclude {sorted({rec['feature'] for rec in te_records})} (or confirm them via "
                    f"confirmed_features if they truly exist at prediction time) and recompute the "
                    f"encoding out-of-fold — e.g. the platform Encoder's entity-grouped OOF target "
                    f"encoding, where each row's value excludes its own fold — then re-validate; the "
                    f"inflated inner-CV score will drop to the honest one."
                ),
                affected_columns=list(dict.fromkeys(
                    [rec["feature"] for rec in te_records]
                    + [rec["encoded_from"] for rec in te_records]
                    + [rec["target"] for rec in te_records]
                )),
            )
        )

    # 4d. CORE: regression target-identity leak screen — datetime arithmetic
    # (Fix wave 3, KC7 §3 + §5 finding 2). On the full 1.46M-row NYC Taxi
    # probe the target trip_duration is an EXACT arithmetic function of two
    # sanctioned columns — duration == dropoff_datetime - pickup_datetime —
    # and dropoff_datetime passed every screen while being the top separating
    # feature in adversarial validation (AUC 1.00 entity_shift). A regression
    # target that correlates ~= 1.0 with a datetime column's raw epoch value
    # or with a pair's difference is a target identity, not a feature: the
    # datetime is (part of) the answer's definition. WARNING severity, never
    # blocking; runs only when >=1 datetime-dtype column exists.
    if rows and target_col_names and series_map:
        datetime_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "datetime"
        ][:_DATETIME_LEAK_MAX_COLUMNS]
        if datetime_cols:
            datetime_offenders: list[dict[str, Any]] = []
            for t_col in target_col_names:
                t_map = series_map.get(t_col)
                if not t_map or len(set(t_map.values())) <= 2:
                    continue  # regression targets only; a binary label has no datetime identity
                dt_series: dict[str, dict[int, float]] = {}
                for dt_col in datetime_cols:
                    parsed: dict[int, float] = {}
                    for i in t_map:
                        if i >= len(rows):
                            continue
                        epoch = _parse_datetime_epoch(rows[i].get(dt_col))
                        if epoch is not None:
                            parsed[i] = epoch
                    if len(parsed) >= _DATETIME_LEAK_MIN_ROWS:
                        dt_series[dt_col] = parsed
                if not dt_series:
                    continue
                # (a) raw-value identities: target ~= the datetime column itself
                # (a timestamp delta against a near-constant reference date).
                for dt_col, parsed in dt_series.items():
                    common = [i for i in t_map if i in parsed]
                    if len(common) < _DATETIME_LEAK_MIN_ROWS:
                        continue
                    r = _pearson_corr([t_map[i] for i in common], [parsed[i] for i in common])
                    if r is not None and abs(r) >= _DATETIME_LEAK_MIN_ABS_R:
                        datetime_offenders.append(
                            {
                                "target": t_col,
                                "column": dt_col,
                                "correlation": round(r, 6),
                                "identity": f"{t_col} ~= {dt_col} (raw datetime value)",
                                "rows_evaluated": len(common),
                            }
                        )
                # (b) pairwise differences: target ~= datetime_a - datetime_b,
                # the taxi shape (duration == dropoff - pickup). Positive r
                # makes the minuend the post-outcome suspect; negative r means
                # the identity runs the other way and the suspect is the
                # subtrahend — either way the LATER datetime (dropoff) is
                # named, not the earlier one.
                dt_names = [name for name in datetime_cols if name in dt_series]
                for a_pos in range(len(dt_names)):
                    for b_pos in range(a_pos + 1, len(dt_names)):
                        a_col, b_col = dt_names[a_pos], dt_names[b_pos]
                        common = [
                            i for i in t_map
                            if i in dt_series[a_col] and i in dt_series[b_col]
                        ]
                        if len(common) < _DATETIME_LEAK_MIN_ROWS:
                            continue
                        differences = [dt_series[a_col][i] - dt_series[b_col][i] for i in common]
                        r = _pearson_corr([t_map[i] for i in common], differences)
                        if r is None or abs(r) < _DATETIME_LEAK_MIN_ABS_R:
                            continue
                        suspect = a_col if r > 0 else b_col
                        identity = (
                            f"{t_col} ~= {a_col} - {b_col}"
                            if r > 0
                            else f"{t_col} ~= {b_col} - {a_col}"
                        )
                        datetime_offenders.append(
                            {
                                "target": t_col,
                                "column": suspect,
                                "correlation": round(r, 6),
                                "identity": identity,
                                "pair": [a_col, b_col],
                                "rows_evaluated": len(common),
                            }
                        )
            if datetime_offenders:
                datetime_offenders.sort(
                    key=lambda rec: (-abs(rec["correlation"]), rec["column"], rec["identity"])
                )
                worst_dt_leak = datetime_offenders[0]
                suspect_columns = list(dict.fromkeys(rec["column"] for rec in datetime_offenders))
                findings.append(
                    DomainFinding(
                        finding_id="core_stat_target_identity_datetime_leak",
                        title="CORE Target-Identity Leak Screen (Datetime Arithmetic)",
                        severity="warning",
                        metric_name="target_datetime_identity_correlation",
                        metric_value={
                            "top_offender": worst_dt_leak,
                            "all_offenders": datetime_offenders,
                            "offender_count": len(datetime_offenders),
                            "abs_r_threshold": _DATETIME_LEAK_MIN_ABS_R,
                            "min_rows": _DATETIME_LEAK_MIN_ROWS,
                            "datetime_columns_screened": [
                                name for name in datetime_cols
                            ],
                        },
                        interpretation=(
                            f"The regression target '{worst_dt_leak['target']}' correlates "
                            f"{worst_dt_leak['correlation']:+.4f} with datetime arithmetic on "
                            f"'{worst_dt_leak['column']}' ({worst_dt_leak['identity']} over "
                            f"{worst_dt_leak['rows_evaluated']} aligned rows) — an exact "
                            f"target-identity, not a feature. KC7 measured this on the NYC Taxi "
                            f"probe: trip_duration == dropoff_datetime - pickup_datetime passed "
                            f"every screen while adversarial validation named dropoff_datetime "
                            f"the top separating feature (AUC 1.00) — the datetime column IS "
                            f"the answer's definition, and any model using it is reading the "
                            f"clock, not learning the trip."
                        ),
                        recommended_action=(
                            f"Drop or benign-exclude {suspect_columns} from the feature matrix: "
                            f"a column the target is computed FROM cannot be a predictor "
                            f"(prediction-time availability is definitionally broken — the "
                            f"dropoff timestamp does not exist until the trip ends). Legitimate "
                            f"leak-free datetime features derived from the SAME columns "
                            f"(hour-of-day, day-of-week from pickup_datetime) are fine. If the "
                            f"identity is intentional (the task predicts a duration), keep the "
                            f"datetimes out of the matrix and engineer the deltas you actually "
                            f"want as explicit features."
                        ),
                        affected_columns=[worst_dt_leak["target"], *suspect_columns][:5],
                    )
                )

    # 4e. CORE: regression target-identity leak screen — numeric sum/difference
    # arithmetic (Fix wave 5, KC9 §"Caught vs missed" — the numeric analog of
    # the wave-3 datetime screen 4d). On the real 10,886-row Bike Sharing
    # mirror, count == casual + registered held on 10,886/10,886 rows and the
    # leak probe sealed 0.02206 RMSLE — 15.3x "better" than the 0.33756
    # winner — while EVERY screen stayed silent. A regression target that is
    # an exact +/-SUM of a small feature subset is the target's definition,
    # not a feature. Deterministic and bounded: pairs + triples of the
    # features most correlated with the target (width guard), >= 30 aligned
    # rows, every aligned row within a 1e-9 scaled tolerance (exact
    # identities only — noise-added near-identities stay silent), with an
    # anchor-row prefilter so the capped enumeration never walks the full
    # matrix per candidate.
    if rows and target_col_names and series_map:
        sum_offenders: list[dict[str, Any]] = []
        for t_col in target_col_names:
            t_map = series_map.get(t_col)
            if not t_map or len(set(t_map.values())) <= 2:
                continue  # regression targets only; a binary label has no sum identity
            # Rank candidates by |Pearson r| with the target: an exact sum
            # identity puts each member among the strongest correlates. Ties
            # break on name — deterministic. Width guard.
            scored: list[tuple[float, str]] = []
            for f_col, f_map in series_map.items():
                if f_col in target_col_names:
                    continue
                common = [i for i in t_map if i in f_map]
                if len(common) < _SUM_IDENTITY_MIN_DISTINCT:
                    continue
                r = _pearson_corr([t_map[i] for i in common], [f_map[i] for i in common])
                scored.append((-abs(r or 0.0), f_col))
            scored.sort()
            ranked = [name for _, name in scored][:_SUM_IDENTITY_MAX_FEATURES]
            if len(ranked) < 2:
                continue
            # Complete-case alignment over the ranked set: target plus every
            # candidate present on the same >= 30 rows.
            aligned = [i for i in t_map if all(i in series_map[f] for f in ranked)]
            if len(aligned) < _SUM_IDENTITY_MIN_ROWS:
                continue
            t_vals = [t_map[i] for i in aligned]
            f_cols_vals = {f: [series_map[f][i] for i in aligned] for f in ranked}
            anchor_positions = list(
                range(0, len(aligned), max(1, len(aligned) // _SUM_IDENTITY_ANCHOR_ROWS))
            )[:_SUM_IDENTITY_ANCHOR_ROWS]

            def _identity_holds(
                signs: tuple[float, ...], combo: tuple[str, ...], positions: range | list[int]
            ) -> float | None:
                """Max scaled residual when the identity holds on ``positions``, else None."""
                worst = 0.0
                for p in positions:
                    total = 0.0
                    for s, f in zip(signs, combo):
                        total += s * f_cols_vals[f][p]
                    residual = t_vals[p] - total
                    scale = max(1.0, abs(t_vals[p]), abs(total))
                    if abs(residual) > _SUM_IDENTITY_TOLERANCE * scale:
                        return None
                    if abs(residual) / scale > worst:
                        worst = abs(residual) / scale
                return worst

            for size in (2, 3):
                if len(ranked) < size:
                    break
                for combo in combinations(ranked, size):
                    if any(
                        len({f_cols_vals[f][p] for p in anchor_positions}) < _SUM_IDENTITY_MIN_DISTINCT
                        for f in combo
                    ):
                        continue  # a constant member cannot carry a sum identity
                    for signs in product((1.0, -1.0), repeat=size):
                        if _identity_holds(signs, combo, anchor_positions) is None:
                            continue  # cheap anchor prefilter: fail on 8 rows, not n
                        worst = _identity_holds(signs, combo, range(len(aligned)))
                        if worst is None:
                            continue
                        terms: list[str] = []
                        for s, name in zip(signs, combo):
                            if not terms:
                                terms.append(name if s > 0 else f"-{name}")
                            else:
                                terms.append(f" {'+' if s > 0 else '-'} {name}")
                        sum_offenders.append(
                            {
                                "target": t_col,
                                "identity": f"{t_col} = {''.join(terms)}",
                                "columns": list(combo),
                                "signs": ["+" if s > 0 else "-" for s in signs],
                                "rows_evaluated": len(aligned),
                                "max_scaled_residual": round(worst, 12),
                            }
                        )
                        break
        if sum_offenders:
            worst_sum = sum_offenders[0]
            suspect_columns = list(dict.fromkeys(c for rec in sum_offenders for c in rec["columns"]))
            findings.append(
                DomainFinding(
                    finding_id="core_stat_target_identity_sum_leak",
                    title="CORE Target-Identity Leak Screen (Numeric Sum/Difference Arithmetic)",
                    severity="critical",
                    metric_name="target_sum_identity_residual",
                    metric_value={
                        "top_offender": worst_sum,
                        "all_offenders": sum_offenders,
                        "offender_count": len(sum_offenders),
                        "tolerance": _SUM_IDENTITY_TOLERANCE,
                        "min_rows": _SUM_IDENTITY_MIN_ROWS,
                        "subset_sizes_screened": [2, 3],
                        "screen_basis": (
                            "exact arithmetic identity: target = +/- sum of a small feature "
                            "subset on every aligned row (1e-9 scaled tolerance)"
                        ),
                    },
                    interpretation=(
                        f"The regression target '{worst_sum['target']}' IS an exact arithmetic "
                        f"identity of its features: {worst_sum['identity']} on "
                        f"{worst_sum['rows_evaluated']} aligned rows (max scaled residual "
                        f"{worst_sum['max_scaled_residual']:.2e} at tolerance "
                        f"{_SUM_IDENTITY_TOLERANCE:g}). KC9 measured this on the real Bike "
                        f"Sharing mirror: count == casual + registered held on 10,886/10,886 "
                        f"rows and the leak probe sealed 0.02206 RMSLE — 15.3x 'better' than "
                        f"the 0.33756 winner — while every screen stayed silent: the numeric "
                        f"analog of KC7's datetime target-identity hole. A column the target is "
                        f"computed FROM is the answer's definition, not a feature."
                    ),
                    recommended_action=(
                        f"Exclude {suspect_columns} from the feature matrix (or benign-exclusion "
                        f"them): a feature whose exact sum IS the target cannot exist at "
                        f"prediction time — the identity never leaves the fit partition. If "
                        f"the decomposition is intentional (KC9's 2nd-place recipe: separate "
                        f"casual/registered models summed at the end), model the components "
                        f"explicitly as TARGETS, never as features of the total, and confirm "
                        f"with a drop-the-feature ablation — the sealed score collapses to the "
                        f"honest level once the identity leaves the matrix (0.02206 -> the "
                        f"honest band on KC9's probe)."
                    ),
                    affected_columns=[worst_sum["target"], *suspect_columns][:5],
                )
            )

    # 4f. CORE: multiclass string-target association screen (Fix wave 5, KC11
    # §3.3 — the campaign's 4th string-label instance). Root cause measured
    # on the 878,049-row SF Crime mirror: `_binary_target_levels` returns None
    # for k>2, so the AUROC family silently skips, and Descript — a
    # deterministic function of Category — sat blessed in "Safe features (8)"
    # next to Resolution (post-outcome). Chosen design (the cheaper,
    # deterministic branch): a string-target vs string-feature exact-match
    # rate — a feature whose every level maps to exactly ONE target class is
    # a label map, the value signature of a label oracle. The per-class
    # one-vs-rest AUROC alternative cannot even see Descript (a string
    # column; AUROC needs numeric features) and adds forking-path
    # multiplicity besides. Guards keep independent categoricals, free text
    # and near-unique keys silent (see the _MC_ASSOC_* constants).
    if rows and target_col_names:
        mc_offenders: list[dict[str, Any]] = []
        for t_col in target_col_names:
            target_raw = {
                idx: row.get(t_col)
                for idx, row in enumerate(rows)
                if isinstance(row, dict) and not _is_null(row.get(t_col))
            }
            if len(target_raw) < _MC_ASSOC_MIN_ROWS:
                continue
            class_counts: Counter[Any] = Counter(_stable_key(v) for v in target_raw.values())
            if not (_MC_ASSOC_MIN_CLASSES <= len(class_counts) <= _MC_ASSOC_MAX_CLASSES):
                continue  # binary is the AUROC family's regime; >100 classes is free text
            for col in profile.columns:
                if col.name in target_col_names or _column_is_phi(col.name):
                    continue
                levels: dict[Any, set[Any]] = {}
                level_rows: Counter[Any] = Counter()
                n_pairs = 0
                for idx, t_raw in target_raw.items():
                    if idx >= len(rows):
                        continue
                    raw = rows[idx].get(col.name)
                    if _is_null(raw):
                        continue
                    key = _stable_key(raw)
                    n_pairs += 1
                    levels.setdefault(key, set()).add(_stable_key(t_raw))
                    level_rows[key] += 1
                if n_pairs < _MC_ASSOC_MIN_ROWS:
                    continue
                n_levels = len(levels)
                if not (_MC_ASSOC_MIN_LEVELS <= n_levels <= _MC_ASSOC_MAX_LEVELS):
                    continue
                if n_levels >= n_pairs:
                    continue  # one level per row: a key, not a label map
                if any(len(tset) > 1 for tset in levels.values()):
                    continue  # every level must map to exactly one class — a deterministic label map
                multirow_levels = sum(1 for key in levels if level_rows[key] >= 2)
                if multirow_levels < _MC_ASSOC_MIN_MULTIROW_LEVELS:
                    continue  # singleton levels are trivially pure: no determinism evidence
                mc_offenders.append(
                    {
                        "target": t_col,
                        "feature": col.name,
                        "classes": len(class_counts),
                        "feature_levels": n_levels,
                        "multirow_levels": multirow_levels,
                        "rows_evaluated": n_pairs,
                        "match_share": 1.0,
                        "direction": "every feature level maps to exactly one target class (deterministic label map)",
                    }
                )
        if mc_offenders:
            worst_mc = mc_offenders[0]
            findings.append(
                DomainFinding(
                    finding_id="core_stat_target_leakage_multiclass_label_map",
                    title="CORE Multiclass String-Target Association Screen (Deterministic Label Map)",
                    severity="critical",
                    metric_name="multiclass_label_match_share",
                    metric_value={
                        "top_offender": worst_mc,
                        "all_offenders": mc_offenders,
                        "offender_count": len(mc_offenders),
                        "match_share_threshold": 1.0,
                        "min_rows": _MC_ASSOC_MIN_ROWS,
                        "screen_basis": (
                            "value signature: every feature level maps to exactly one target "
                            "class over >= 30 aligned rows with >= 3 multi-row levels"
                        ),
                    },
                    interpretation=(
                        f"'{worst_mc['feature']}' is a deterministic label map of the "
                        f"{worst_mc['classes']}-class target '{worst_mc['target']}': each of its "
                        f"{worst_mc['feature_levels']} levels carries exactly one target class "
                        f"over {worst_mc['rows_evaluated']} aligned rows (100% label-prediction "
                        f"rate) — it IS the answer in disguise. KC11 measured this on the "
                        f"878,049-row SF Crime mirror: `_binary_target_levels` returns None for "
                        f"k>2, the AUROC family silently skipped, and Descript — a "
                        f"deterministic function of Category — was blessed into 'Safe features "
                        f"(8)' next to Resolution: the campaign's 4th string-label instance."
                    ),
                    recommended_action=(
                        f"Exclude-unless-confirmed {sorted({rec['feature'] for rec in mc_offenders})} "
                        f"from the feature matrix: a deterministic label map has no "
                        f"prediction-time availability. Verify each is absent at prediction "
                        f"time BY DESIGN (train-only columns like Descript/Resolution are "
                        f"post-outcome by construction — see the train-only column screen), "
                        f"and confirm with a drop-the-feature ablation before stating the "
                        f"finding: the sealed metric collapses to the honest level without "
                        f"the oracle."
                    ),
                    affected_columns=list(dict.fromkeys(
                        [rec["feature"] for rec in mc_offenders]
                        + [rec["target"] for rec in mc_offenders]
                    ))[:5],
                )
            )

    # 4g. CORE: train-only column detection (Fix wave 5, KC11 §3.3 — the
    # GENERAL Descript/Resolution catch, by presence and not by value). The
    # two SF Crime label oracles are defined by WHERE they exist: columns
    # present in the fit partition and absent from the declared test
    # partition are post-outcome/label-oracle candidates — Descript is a
    # deterministic function of Category, Resolution is the case outcome,
    # and check blessed both as "safe" because no screen compared the
    # partitions. The declaration arrives on DatasetProfile.metadata under
    # TRAIN_ONLY_TEST_COLUMNS_KEY (the caller-metadata channel), so both the
    # harness and `check` consume it; the resolved target is excluded — a
    # label absent from the test partition is by design, never a finding.
    declared_test_columns = (profile.metadata or {}).get(TRAIN_ONLY_TEST_COLUMNS_KEY)
    if isinstance(declared_test_columns, list) and declared_test_columns and all(
        isinstance(name, str) and name.strip() for name in declared_test_columns
    ):
        declared_set = set(declared_test_columns)
        target_name_set_4g = set(target_col_names)
        train_only = [
            c.name
            for c in profile.columns
            if c.name not in declared_set and c.name not in target_name_set_4g
        ]
        if train_only:
            findings.append(
                DomainFinding(
                    finding_id="core_stat_train_only_columns",
                    title="CORE Train-Only Column Screen (Fit-Partition-Only Columns)",
                    severity="warning",
                    metric_name="train_only_columns",
                    metric_value={
                        "train_only_columns": train_only[:12],
                        "train_only_column_count": len(train_only),
                        "declared_test_column_count": len(declared_set),
                        "metadata_key": TRAIN_ONLY_TEST_COLUMNS_KEY,
                        "targets_absent_from_test": sorted(
                            t for t in target_col_names if t not in declared_set
                        ),
                        "screen_basis": (
                            "presence, not values: columns in the fit partition but absent "
                            "from the declared test partition"
                        ),
                    },
                    interpretation=(
                        f"{len(train_only)} column(s) exist in the fit partition but are absent "
                        f"from the declared test partition ({TRAIN_ONLY_TEST_COLUMNS_KEY}): "
                        f"{train_only[:6]}. A train-only column is a post-outcome/label-oracle "
                        f"candidate — verify it is absent at prediction time by design. KC11 "
                        f"measured the shape on the 878,049-row SF Crime mirror: Descript (a "
                        f"deterministic function of Category) and Resolution (post-outcome) "
                        f"exist only in train, and `check` blessed both into 'Safe features "
                        f"(8)' because no screen compared the partitions."
                    ),
                    recommended_action=(
                        f"Verify {train_only[:6]} are absent at prediction time BY DESIGN "
                        f"(schema documentation or the data owner), and exclude them from the "
                        f"feature matrix unless confirmed — a column that cannot be produced "
                        f"at scoring time must not carry the model's signal. Legitimate "
                        f"metadata columns can be recorded via confirmed_features; the "
                        f"declaration stays on profile metadata key "
                        f"'{TRAIN_ONLY_TEST_COLUMNS_KEY}' so every re-check stays honest."
                    ),
                    affected_columns=train_only[:5],
                )
            )

    # 5. CORE: minority-class imbalance screen on binary-looking targets.
    if rows and target_col_names and series_map:
        imbalanced_targets: list[dict[str, Any]] = []
        for t_col in target_col_names:
            t_map = series_map.get(t_col)
            if not t_map or len(t_map) < _IMBALANCE_MIN_ROWS:
                continue
            if len(set(t_map.values())) > 2:
                # Task-aware guard (KC1): a continuous regression target has no
                # classes. The binary screen misfired on the Ames run verbatim -
                # "SalePrice, minority_share 0.0, positives 1460, negatives 0" -
                # because every price exceeded the 0.5 class threshold. Same
                # guard convention as the AUROC screens above.
                continue
            n_pos = sum(1 for v in t_map.values() if v > 0.5)
            n_neg = len(t_map) - n_pos
            minority_share = min(n_pos, n_neg) / len(t_map)
            if minority_share < _IMBALANCE_MINORITY_SHARE:
                imbalanced_targets.append(
                    {
                        "target": t_col,
                        "minority_share": round(minority_share, 4),
                        "positives": n_pos,
                        "negatives": n_neg,
                        "rows": len(t_map),
                    }
                )
        if imbalanced_targets:
            findings.append(
                DomainFinding(
                    finding_id="core_stat_class_imbalance",
                    title="CORE Minority-Class Imbalance Screen",
                    severity="warning",
                    metric_name="minority_class_share",
                    metric_value={
                        "imbalanced_targets": imbalanced_targets[:5],
                        "threshold": _IMBALANCE_MINORITY_SHARE,
                    },
                    interpretation=(
                        f"{len(imbalanced_targets)} binary target(s) have a minority class below "
                        f"{_IMBALANCE_MINORITY_SHARE:.0%} of labeled rows; accuracy and AUC will be "
                        f"misleading without imbalance-aware training and metrics."
                    ),
                    recommended_action=(
                        "Tune the decision threshold on the operating cost first (a 0.50 cut-off "
                        "is rarely right below 5% prevalence); resampling is NOT recommended — it "
                        "shows no AUROC gain and damages calibration (intercept <= -4.5 at 1% "
                        "prevalence; Elor 2022; van den Goorbergh 2022; Blagus & Lusa 2013). If "
                        "resampling is used anyway, validate calibration (Brier/slope/intercept) "
                        "before AND after and treat resampled CV scores as optimistic. Use "
                        "stratified CV and class weights, and report PR-AUC, recall@precision and "
                        "Brier score instead of raw accuracy."
                    ),
                    affected_columns=[t["target"] for t in imbalanced_targets][:5],
                )
            )

    # 6. CORE: zero-inflation screen on quantitative columns.
    if rows and series_map:
        zero_inflated: list[dict[str, Any]] = []
        for col_name, idx_map in series_map.items():
            if col_name in target_col_names or len(idx_map) < _ZERO_INFLATION_MIN_ROWS:
                continue
            zero_share = sum(1 for v in idx_map.values() if v == 0.0) / len(idx_map)
            if zero_share > _ZERO_INFLATION_SHARE:
                zero_inflated.append(
                    {
                        "column": col_name,
                        "zero_share": round(zero_share, 4),
                        "rows": len(idx_map),
                    }
                )
        if zero_inflated:
            findings.append(
                DomainFinding(
                    finding_id="core_stat_zero_inflation",
                    title="CORE Zero-Inflation Screen",
                    severity="warning",
                    metric_name="zero_value_share",
                    metric_value={
                        "zero_inflated_columns": zero_inflated[:8],
                        "threshold": _ZERO_INFLATION_SHARE,
                    },
                    interpretation=(
                        f"{len(zero_inflated)} quantitative column(s) exceed "
                        f"{_ZERO_INFLATION_SHARE:.0%} exact zeros; zero-inflated targets need "
                        f"two-stage (hurdle/Tweedie) or ZIP modeling rather than plain OLS/GBDT."
                    ),
                    recommended_action=(
                        "Model the zero-generating process explicitly (hurdle / Tweedie / zero-inflated "
                        "models), add an explicit is_zero indicator, and evaluate with MAE by zero/non-zero strata."
                    ),
                    affected_columns=[z["column"] for z in zero_inflated][:5],
                )
            )

    # 7. CORE: high-missingness column screen.
    if profile.row_count >= _MISSINGNESS_MIN_ROWS:
        missing_cols = [
            {"column": c.name, "null_ratio": round(c.null_ratio, 4)}
            for c in profile.columns
            if c.null_ratio > _MISSINGNESS_RATIO
        ]
        if missing_cols:
            worst_ratio = max(m["null_ratio"] for m in missing_cols)
            findings.append(
                DomainFinding(
                    finding_id="core_stat_missing_value_columns",
                    title="CORE High-Missingness Column Screen",
                    severity="warning" if worst_ratio > 0.5 else "info",
                    metric_name="null_ratio",
                    metric_value={
                        "columns": missing_cols[:8],
                        "threshold": _MISSINGNESS_RATIO,
                    },
                    interpretation=(
                        f"{len(missing_cols)} column(s) exceed {_MISSINGNESS_RATIO:.0%} missing values "
                        f"(worst: {worst_ratio:.0%}); missingness may be informative (MNAR) rather than random."
                    ),
                    recommended_action=(
                        "Add explicit missingness indicator features, test MCAR/MAR/MNAR mechanisms, and "
                        "avoid mean imputation on skewed columns; consider dropping columns above 50% nulls."
                    ),
                    affected_columns=[m["column"] for m in missing_cols][:5],
                )
            )

    # 7b. CORE: pinned-TARGET null-share screen (Fix wave 3, KC4 HHP §3.3,
    # fix 5b). The generic high-missingness screen above treats every column
    # alike ("missingness may be informative (MNAR)") — which is exactly how
    # KC4's sharpest self-inflicted wound stayed quiet: the skew gate
    # recommended log_transform on the zero-inflated DaysInHospital target
    # (84.52% exact zeros), the registered action is log(x) ("Non-positive
    # cells become null"), the applied v2 left 64,269/76,038 NULL — and
    # `check` on v2 stayed exit 0 because a >20%-null TARGET reads as one
    # more MNAR column. Only `explain` caught the missingness delta. A
    # pinned target this empty is almost never original data: a transform or
    # prep action destroyed it, and the very next check/harness run must say
    # so loudly, naming the target and the likely cause. Severity: warning
    # above 20% (the same bar as every missingness screen), CRITICAL above
    # 50% — KC4's 84.52% case — because a majority-null target is unusable
    # for training, not merely noisy. (DomainFinding has no 'blocker' tier;
    # critical is the loudest severity this layer can emit.)
    if profile.row_count >= _TARGET_NULL_SHARE_MIN_ROWS:
        destroyed_targets: list[dict[str, Any]] = []
        target_name_set = set(target_col_names)
        for col in profile.columns:
            if col.name not in target_name_set:
                continue
            if col.null_ratio <= _TARGET_NULL_SHARE_WARNING:
                continue
            destroyed_targets.append(
                {
                    "target": col.name,
                    "null_ratio": round(col.null_ratio, 4),
                    "null_rows": int(round(col.null_ratio * profile.row_count)),
                    "total_rows": profile.row_count,
                    "severity_tier": (
                        "critical" if col.null_ratio > _TARGET_NULL_SHARE_CRITICAL else "warning"
                    ),
                }
            )
        if destroyed_targets:
            destroyed_targets.sort(key=lambda entry: (-entry["null_ratio"], entry["target"]))
            worst_null_target = destroyed_targets[0]
            findings.append(
                DomainFinding(
                    finding_id="core_stat_target_null_share",
                    title="CORE Pinned-Target Null-Share Screen (Transform-Destruction Check)",
                    severity=(
                        "critical"
                        if worst_null_target["null_ratio"] > _TARGET_NULL_SHARE_CRITICAL
                        else "warning"
                    ),
                    metric_name="target_null_share",
                    metric_value={
                        "targets": destroyed_targets[:5],
                        "warning_threshold": _TARGET_NULL_SHARE_WARNING,
                        "critical_threshold": _TARGET_NULL_SHARE_CRITICAL,
                        "screen_basis": (
                            "the PINNED target is checked apart from generic column "
                            "missingness: a transform or prep action may have destroyed it "
                            "(KC4 HHP 3.3: log_transform on an 84.52%-zero target made it "
                            "84.52% null and check stayed green)"
                        ),
                    },
                    interpretation=(
                        f"The pinned target '{worst_null_target['target']}' is "
                        f"{worst_null_target['null_ratio']:.1%} null "
                        f"({worst_null_target['null_rows']} of {worst_null_target['total_rows']} "
                        f"rows) — a transform or prep action may have destroyed it. KC4 HHP §3.3 "
                        f"measured the exact shape: the skew gate recommended log_transform on a "
                        f"zero-inflated count target, the registered action nulls non-positive "
                        f"cells, and the target went 84.52% null while `check` stayed green — "
                        f"only `explain` caught the delta. A target this empty is almost never "
                        f"original data."
                    ),
                    recommended_action=(
                        f"Stop and inspect '{worst_null_target['target']}' before any training: "
                        f"compare its null share against the previous version (explain/compare "
                        f"computes the missingness delta). If a transform caused it, prefer the "
                        f"log1p convention (KC4's zero-inflated targets: log1p keeps the zeros; "
                        f"log(x) nulls them) or re-register the pre-transform version, and re-run "
                        f"check. Do not impute a destroyed target — imputation would fabricate "
                        f"the labels the model is judged on."
                    ),
                    affected_columns=[entry["target"] for entry in destroyed_targets][:5],
                )
            )

    # 8. CORE: exact duplicate row screen.
    n_local_rows = len(rows)
    # Fix wave 2 (KC3 §3.5b; R10 §4 bug 2 / §6 item 1): the row key must
    # ignore identifier-role columns (profiler dtype or tag) and the target.
    # The full-row key was blinded by unique row keys: KC3 measured 4,940
    # duplicated rows (6.5%) on Santander that stayed invisible because their
    # 'ID' values differed, plus 133 groups (2,544 rows) identical in every
    # feature but carrying conflicting labels — pairs a target-in-key hash
    # can never collide. Both classes now surface: rows differing only in
    # identifier columns count as duplicates, keyed groups with >1 distinct
    # label are counted as the most dangerous (label-noise) class, and the
    # R10 prototype measured 60/184 fixture duplicates (0 today) plus both
    # designed conflicting-label groups. The ratio threshold and severity
    # are unchanged; the degenerate exemption now keys on variance among
    # the KEYED columns (a table that varies only in identifiers or the
    # target has no analytical duplicate signal, so it stays silent).
    #
    # Fix wave 3 (KC7 §5 finding 1): the ID-excluded key is only VALID when
    # at least _DUPLICATE_MIN_KEYED_COLUMNS non-identifier, non-target columns
    # remain to carry identity. On Instacart's order_products__train (1.38M
    # rows: order_id, product_id, add_to_cart_order, reordered) the exclusion
    # degenerated the key to add_to_cart_order ALONE — 99.4% false
    # "duplicates" and 43 false conflicting-label groups on a table where
    # duckDB finds ZERO duplicate (order_id, product_id) pairs. "Blinded by
    # IDs on Santander, blinded by their absence here." Fewer than two key
    # columns left -> fall back to the full-row-minus-target key: real
    # full-row duplicates (same identifier twice, the double-logged entry)
    # still collide, but a unique identifier in the key can never fabricate
    # duplicates the way one small-int column does. The fallback is
    # disclosed in the finding (key_mode) with the honest note.
    excluded_key_names = {
        c.name
        for c in profile.columns
        if c.dtype == "identifier" or "identifier" in c.semantic_tags
    } | set(target_col_names)
    keyed_columns = [c.name for c in profile.columns if c.name not in excluded_key_names]
    identity_key_mode = (
        "identifier_excluded"
        if len(keyed_columns) >= _DUPLICATE_MIN_KEYED_COLUMNS
        else "full_row_fallback"
    )
    if identity_key_mode == "full_row_fallback":
        # Insufficient non-ID columns for the identity key: key the full row
        # minus the target(s) — identifiers back in, target still out so a
        # same-key/different-label pair can still collide as label noise.
        key_columns = [c.name for c in profile.columns if c.name not in set(target_col_names)]
    else:
        key_columns = keyed_columns
    key_column_set = set(key_columns)
    if (
        n_local_rows >= _DUPLICATE_MIN_ROWS
        and key_column_set
        and any(c.unique_count > 1 for c in profile.columns if c.name in key_column_set)
    ):
        seen_rows: set[str] = set()
        label_groups: dict[str, set[str]] = {}
        duplicate_count = 0
        for row in rows:
            # Canonical, unhashable-safe row key: sort by repr of key, then
            # repr the pairs — computed over the non-identifier, non-target
            # columns only.
            key = repr(sorted(
                ((name, value) for name, value in row.items() if name in key_column_set),
                key=lambda kv: repr(kv[0]),
            ))
            if key in seen_rows:
                duplicate_count += 1
            else:
                seen_rows.add(key)
            if target_col_names:
                label = repr(sorted(
                    ((name, row[name]) for name in target_col_names if name in row),
                    key=lambda kv: repr(kv[0]),
                ))
                label_groups.setdefault(key, set()).add(label)
        conflicting_label_groups = sum(1 for labels in label_groups.values() if len(labels) > 1)
        duplicate_ratio = duplicate_count / n_local_rows
        if duplicate_ratio > _DUPLICATE_RATIO:
            if identity_key_mode == "identifier_excluded":
                key_scope = (
                    "exact duplicates across all columns"
                    if not excluded_key_names
                    else "duplicates across the non-identifier, non-target columns "
                         f"(row key ignores {sorted(excluded_key_names)})"
                )
            else:
                # The honest note (KC7 finding 1): the identity key could not
                # be built from the surviving non-ID columns, so the screen
                # fell back to the full row (minus the target).
                key_scope = (
                    "duplicates across the full row minus the target "
                    f"(insufficient non-ID columns for the identity key: fewer than "
                    f"{_DUPLICATE_MIN_KEYED_COLUMNS} non-identifier, non-target columns "
                    f"remained after excluding {sorted(excluded_key_names)})"
                )
            interpretation = (
                f"{duplicate_count} of {n_local_rows} rows ({duplicate_ratio:.1%}) are {key_scope}; "
                f"duplicated records inflate effective sample size and leak rows "
                f"across train/validation splits — duplicates inflate metrics (up to +1.5pp AUC, "
                f"arXiv 2611.18598 preprint)."
            )
            recommended_action = (
                "Deduplicate on the full row (or on the natural entity key) before splitting; "
                "use GroupKFold on the entity to keep duplicates inside a single fold."
            )
            if conflicting_label_groups:
                interpretation += (
                    f" {conflicting_label_groups} duplicate group(s) carry conflicting labels — "
                    "identical features with different targets are label noise, the most "
                    "dangerous duplicate class (KC3 measured 133 such groups on Santander)."
                )
                recommended_action += (
                    " Resolve the conflicting labels first — a plain deduplicate would keep one "
                    "row's label by row order alone."
                )
            findings.append(
                DomainFinding(
                    finding_id="core_stat_duplicate_rows",
                    title="CORE Exact Duplicate Row Screen",
                    severity="warning",
                    metric_name="duplicate_row_ratio",
                    metric_value={
                        "duplicate_rows": duplicate_count,
                        "total_rows": n_local_rows,
                        "ratio": round(duplicate_ratio, 4),
                        "threshold": _DUPLICATE_RATIO,
                        "key_excluded_columns": sorted(excluded_key_names),
                        "key_columns": sorted(key_columns),
                        "key_mode": identity_key_mode,
                        "min_keyed_columns": _DUPLICATE_MIN_KEYED_COLUMNS,
                        "conflicting_label_groups": conflicting_label_groups,
                    },
                    interpretation=interpretation,
                    recommended_action=recommended_action,
                    affected_columns=[c.name for c in profile.columns[:5]],
                )
            )

    # 8b. CORE: entity-panel split risk (P1.1, Round 7).
    # Wired directly after the duplicate-row screen: exact duplicate rows are the
    # row-level special case, repeated entities are the panel-level general case
    # (distinct finding id, so both can fire side by side without duplicating IDs).
    # Evidence: EEG segment- vs subject-holdout 99.8% -> 53.0% (chance),
    # doi:10.3389/fnins.2024.1373515; IEEE-CIS fraud AUC 0.997 seen vs 0.921
    # unseen client UIDs; Kapoor & Narayanan 8-type leakage taxonomy ('non-
    # independence'). Detection is the shared detect_entity_panel_columns rule
    # also used by /verify split-procedure claims.
    entity_records = detect_entity_panel_columns(profile, rows)
    if entity_records:
        worst_entity = entity_records[0]
        findings.append(
            DomainFinding(
                finding_id="core_stat_entity_panel_split_risk",
                title="CORE Entity-Panel Split Risk (Repeated Entities Across Rows)",
                severity="warning",
                metric_name="entity_rows_per_entity",
                metric_value={
                    "primary_entity_column": worst_entity["column"],
                    "rows_per_entity": worst_entity["rows_per_entity"],
                    "distinct_entities": worst_entity["entities"],
                    "rows_sampled": worst_entity["rows"],
                    "duplicate_entity_overlap_share": worst_entity["duplicate_entity_overlap_share"],
                    "entity_columns": entity_records[:8],
                    "min_rows_guard": _ENTITY_MIN_ROWS,
                    "min_distinct_entities_guard": _ENTITY_MIN_DISTINCT_ENTITIES,
                    "min_rows_per_entity_guard": _ENTITY_MIN_ROWS_PER_ENTITY,
                },
                interpretation=(
                    f"Entity-like identifier column '{worst_entity['column']}' repeats across rows "
                    f"(~{worst_entity['rows_per_entity']:.2f} rows per entity: {worst_entity['entities']} "
                    f"entities over {worst_entity['rows']} sampled rows; "
                    f"{worst_entity['duplicate_entity_overlap_share']:.1%} duplicate-entity overlap "
                    f"share — rows that are repeat observations of an already-seen entity): the same "
                    f"entity would span train/test under row-level splits — split by "
                    f"{worst_entity['column']} (GroupKFold/group split); entity overlap inflates AUROC "
                    f"(EEG 99.8% -> 53% subject-heldout; doi:10.3389/fnins.2024.1373515)."
                ),
                recommended_action=(
                    f"Split by '{worst_entity['column']}' with a group-aware split (GroupKFold / "
                    f"leave-one-entity-out) so no entity spans train and test; never shuffle rows of "
                    f"one entity across the split. Report seen-vs-unseen entity performance separately "
                    f"(IEEE-CIS fraud: AUC 0.997 on seen client UIDs vs 0.921 on unseen) and treat the "
                    f"unseen-entity number as the real one."
                ),
                affected_columns=[rec["column"] for rec in entity_records[:5]],
            )
        )

    # 9. CORE: sentinel-string missingness screen (P1-6).
    # '?' (and 'NA'/'N/A'/'none'/'null'/'-') encoded as string values are a
    # distinct missingness channel: the profiler folds the latter five into
    # null_ratio, but '?' stays a "value" and was invisible on real data
    # (Diabetes-130 'weight': 96.9% '?'). Values are compared stripped, so
    # whitespace-padded tokens (' ?') are normalized and counted.
    if rows and max(len(rows), profile.row_count) >= _SENTINEL_MIN_ROWS:
        n_sentinel_rows = len(rows)
        flagged_sentinels: list[dict[str, Any]] = []
        question_mark_counts: dict[str, int] = {}
        for col in profile.columns:
            sentinel_count = 0
            qm_count = 0
            sentinel_counter: Counter[str] = Counter()
            for row in rows:
                v = row.get(col.name)
                if isinstance(v, str):
                    s = v.strip().lower()
                    if s in _SENTINEL_STRINGS:
                        sentinel_count += 1
                        sentinel_counter[s] += 1
                        if s == "?":
                            qm_count += 1
            if qm_count:
                question_mark_counts[col.name] = qm_count
            sentinel_ratio = sentinel_count / n_sentinel_rows
            if sentinel_ratio > _SENTINEL_RATIO:
                flagged_sentinels.append(
                    {
                        "column": col.name,
                        "sentinel_ratio": round(sentinel_ratio, 4),
                        "dominant_sentinel": (
                            sentinel_counter.most_common(1)[0][0]
                            if sentinel_counter
                            else None
                        ),
                        "question_mark_count": qm_count,
                    }
                )
        if flagged_sentinels:
            worst_sentinel = max(f["sentinel_ratio"] for f in flagged_sentinels)
            findings.append(
                DomainFinding(
                    finding_id="core_stat_sentinel_string_columns",
                    title="CORE Sentinel-String Missingness Screen",
                    severity="warning",
                    metric_name="sentinel_string_ratio",
                    metric_value={
                        "columns": flagged_sentinels[:8],
                        "threshold": _SENTINEL_RATIO,
                        "sentinel_tokens": ["?", "NA", "N/A", "none", "null", "-"],
                        "question_mark_counts": question_mark_counts,
                        "worst_sentinel_ratio": round(worst_sentinel, 4),
                    },
                    interpretation=(
                        f"{len(flagged_sentinels)} column(s) encode missingness as sentinel strings "
                        f"(worst: {worst_sentinel:.1%}). 'NA'/'N/A'/'none'/'null'/'-' are already folded "
                        f"into null_ratio by the profiler, but '?' is NOT — '?-heavy' columns are invisible "
                        f"to the null-ratio screens and must be recoded to explicit nulls."
                    ),
                    recommended_action=(
                        "Replace sentinel tokens ('?', 'NA', 'N/A', 'none', 'null', '-') with explicit nulls, "
                        "add missingness indicator features, and never let sentinel strings coerce a numeric "
                        "gate input (see coerce_numeric_values and the fail-loud gate policy)."
                    ),
                    affected_columns=[f["column"] for f in flagged_sentinels][:5],
                )
            )

    # 9b. CORE: sentinel-value screen for numeric columns (the 999.99 / $1.2T
    # class). The string screen above catches '?'/NA/none tokens; numeric
    # columns hide missingness behind a DEFAULTED NUMBER instead — HPSA scores
    # of 999.99, rate columns capped at 999, market caps defaulted to 1.2
    # trillion. Such a value sails through null_ratio (it is a "value") and
    # corrupts every mean/std/bin built on the column. Fires when a single
    # non-null value exceeds 20% of a numeric column that is monetary-tagged
    # or has continuous-looking stats; identifier/categorical/status roles
    # are excluded (a numeric status code is a category, not a measurement),
    # and exact zeros stay with the zero-inflation screen (6) above — EXCEPT
    # (fix wave 10 batch B, KC16) on SEMANTIC-PRIOR columns (year/date,
    # gps/lat/long, population/count/amount): there a 0-dominant value is a
    # sentinel candidate (the Pump it Up construction_year/gps_height/
    # population 0-coded missingness the winners median-repaired), flagged
    # with its own evidence string so the prep layer can propose the repair
    # with the measured citation.
    if rows and max(len(rows), profile.row_count) >= _SENTINEL_MIN_ROWS:
        flagged_numeric: list[dict[str, Any]] = []
        for col in profile.columns:
            if col.dtype != "numeric" or col.name in target_col_names:
                continue
            if "identifier" in col.semantic_tags or "status" in col.semantic_tags:
                continue
            numbers = [value for row in rows
                       if (value := parse_dirty_numeric(row.get(col.name))) is not None]
            if len(numbers) < _SENTINEL_MIN_ROWS:
                continue
            counts = Counter(numbers)
            # Deterministic dominant value: highest count, ties broken by repr.
            value, count = max(counts.items(), key=lambda item: (item[1], repr(item[0])))
            share = count / len(numbers)
            # Fix wave 10 batch B (KC16): the 0-sentinel semantic-prior route.
            zero_prior = value == 0.0 and _zero_sentinel_semantic_prior(col.name)
            if share <= _SENTINEL_RATIO or (value == 0.0 and not zero_prior):
                continue
            if _bounded_integer_scale(numbers):
                # Ordinal-mode exclusion (competition fix wave 1, KC1): a
                # dominant integer on a bounded integer scale is the scale's
                # MODE, not a defaulted sentinel — the Ames run flagged
                # OverallCond=5 (56%) and BedroomAbvGr=3 (55%) as sentinels.
                # The true sentinel families stay in scope by construction:
                # 999.99 is fractional, and the GMSC 96/98 markers span 0-98,
                # far beyond any ordinal range. Unchanged for the 0-sentinel
                # route: a bounded count scale's 0-mode (day_of_week=0,
                # BedroomAbvGr=0) is an ordinal mode whatever the name
                # promises — the KC16 columns are all WIDE-range columns.
                continue
            monetary = "monetary" in col.semantic_tags
            if not (monetary or _numeric_column_looks_continuous(numbers) or zero_prior):
                continue
            flagged_numeric.append(
                {
                    "column": col.name,
                    "value": value,
                    "share": round(share, 4),
                    "rows": len(numbers),
                    "evidence": (
                        "zero-sentinel on semantic-prior column"
                        if zero_prior
                        else "monetary-tagged"
                        if monetary
                        else "continuous-looking stats"
                    ),
                }
            )
        if flagged_numeric:
            flagged_numeric.sort(key=lambda entry: (-entry["share"], entry["column"]))
            worst_numeric = flagged_numeric[0]
            findings.append(
                DomainFinding(
                    finding_id="core_stat_sentinel_numeric_columns",
                    title="CORE Sentinel-Value Screen (Numeric Columns)",
                    severity="warning",
                    metric_name="sentinel_numeric_share",
                    metric_value={
                        "columns": flagged_numeric[:8],
                        "threshold": _SENTINEL_RATIO,
                        "worst_sentinel_ratio": worst_numeric["share"],
                    },
                    interpretation=(
                        f"{len(flagged_numeric)} numeric column(s) carry one dominant value above "
                        f"{_SENTINEL_RATIO:.0%}: '{worst_numeric['column']}' is "
                        f"{worst_numeric['value']:g} on {worst_numeric['share']:.1%} of its "
                        f"non-null rows — possible defaulted/sentinel value (the numeric analogue "
                        f"of '?-coded missingness); it corrupts means, standard deviations and "
                        f"bins built on the column."
                    ),
                    recommended_action=(
                        "Confirm with the data owner whether the dominant value encodes 'unknown' "
                        "(HPSA-999.99-style defaults, capped rates, placeholder magnitudes); if so, "
                        "recode it to an explicit null plus a missingness indicator, and never let "
                        "a sentinel coerce a numeric gate input (see coerce_numeric_values and the "
                        "fail-loud gate policy)."
                    ),
                    affected_columns=[entry["column"] for entry in flagged_numeric][:5],
                )
            )

    # 9c. CORE: hash-shaped identifier screen (Wave 2, Item 3 — the PetFinder
    # answer-smuggling signature). An identifier-role column that is ~100%
    # unique, fixed-length and pure hex (or padded base64) with no separators
    # is a digest, not a key: the Kaggle PetFinder winners hashed scraped
    # target labels into an external dataset's ID column and decoded them in
    # obfuscated code. WARNING only (never blocking): the remediation is a
    # provenance check of the external file, not an ingest failure. Legit
    # dashed UUIDs / decimal ids / categorical codes are tested non-targets.
    if rows and max(len(rows), profile.row_count) >= _HASH_ID_MIN_ROWS:
        hash_records = detect_hash_shaped_identifier_columns(profile, rows)
        if hash_records:
            worst_hash = hash_records[0]
            findings.append(
                DomainFinding(
                    finding_id="core_stat_hash_shaped_identifier_columns",
                    title="CORE Hash-Shaped Identifier Screen (PetFinder answer-smuggling signature)",
                    severity="warning",
                    metric_name="hash_shaped_identifier_columns",
                    metric_value={
                        "columns": hash_records[:8],
                        "hex_digest_lengths_chars": sorted(_HASH_HEX_LENGTHS),
                        "base64_digest_lengths_chars": sorted(_HASH_B64_LENGTHS),
                        "unique_share_threshold": _HASH_ID_UNIQUE_SHARE,
                        "min_rows": _HASH_ID_MIN_ROWS,
                        "screen_basis": (
                            "value signature: identifier role + ~100% unique + fixed length + pure "
                            "hex/padded-base64 charset, no separators"
                        ),
                    },
                    interpretation=(
                        f"{len(hash_records)} identifier-role column(s) carry the hash-digest value "
                        f"signature: '{worst_hash['column']}' is {worst_hash['digest_length']}-character "
                        f"{worst_hash['encoding']}, unique on {worst_hash['unique_share']:.0%} of its "
                        f"{worst_hash['rows']} non-null rows. This is the PetFinder case (R4 security "
                        "review item 4): the winning team hashed scraped target labels into an innocuous "
                        "external dataset's ID column and decoded them in obfuscated code — an ID column "
                        "that is actually a one-way encoding of the answer sails through every identifier "
                        "screen as an ordinary key."
                    ),
                    recommended_action=(
                        "Do not join on or retain this column without provenance: ask where the external "
                        "file came from and what its ID column encodes. Note the honest dual use — this "
                        "shape is also how HIPAA Safe Harbor de-identification hashes an MRN, which is "
                        "exactly why the finding is a WARNING (never blocking): for EITHER case the "
                        "remediation is documented provenance (what was hashed, by whom, with what salt), "
                        "and a benchmark submission joining un-provenanced external digests should be "
                        "treated as disqualified. Legitimate dashed UUIDs, Snowflake-style decimal ids "
                        "and repeated categorical codes do NOT match this signature (tested non-targets)."
                    ),
                    affected_columns=[rec["column"] for rec in hash_records][:5],
                )
            )

    # 9d. CORE: extreme-point review screen (competition fix wave 1, KC1).
    # Deterministic robust-fence pass over every numeric column: points beyond
    # Tukey's far-out fence (Q1-3*IQR / Q3+3*IQR) are named for REVIEW with
    # 1-based row positions — never blocking, never a drop command: a
    # far-out point may be a data error (the Ames GrLivArea mansions that
    # sold cheap are the classic removal case) or a legitimate extreme (the
    # $755K house IS real), and only the operator can tell them apart. The
    # measured Ames target: GrLivArea flags exactly the famous outliers Ids
    # 524/1299 (with 692/1183, the two consistent mansions). Guards keep the
    # screen quiet where it has nothing to say: bounded ordinal/count integer
    # scales (the shared _bounded_integer_scale rule), binary columns,
    # degenerate IQR=0 near-constant columns (zero-inflation owns those) and
    # identifier/status roles. GMSC discipline: DebtRatio max 329,664 and
    # RUOL max 50,708 surface as extreme points (KC2's home-turf verdict),
    # while ordinal columns do not.
    if rows and series_map and max(len(rows), profile.row_count) >= _OUTLIER_MIN_ROWS:
        profile_columns = {c.name: c for c in profile.columns}
        extreme_columns: list[dict[str, Any]] = []
        for col_name, idx_map in series_map.items():
            col = profile_columns.get(col_name)
            if col is not None and (
                col.dtype == "identifier"
                or "identifier" in col.semantic_tags
                or "status" in col.semantic_tags
            ):
                continue
            values = sorted(idx_map.values())
            n = len(values)
            if n < _OUTLIER_MIN_ROWS or len(set(values)) <= 2:
                continue
            if _bounded_integer_scale(values):
                continue  # ordinal/count scale: a far-out "point" is just the scale's top step
            q25 = values[max(0, int(0.25 * (n - 1)))]
            q75 = values[min(n - 1, int(0.75 * (n - 1)))]
            iqr = q75 - q25
            if iqr <= 0:
                continue  # near-constant column: the zero-inflation screen owns it
            hi_fence = q75 + _OUTLIER_FENCE_IQR * iqr
            lo_fence = q25 - _OUTLIER_FENCE_IQR * iqr
            hits = [
                (index, value, value - hi_fence if value > hi_fence else lo_fence - value)
                for index, value in idx_map.items()
                if value > hi_fence or value < lo_fence
            ]
            if not hits:
                continue
            # Most extreme first (distance beyond the violated fence), row
            # position breaking ties: deterministic total order.
            hits.sort(key=lambda hit: (-hit[2], hit[0]))
            extreme_columns.append(
                {
                    "column": col_name,
                    "count": len(hits),
                    "share": round(len(hits) / n, 4),
                    "fence_low": round(lo_fence, 4),
                    "fence_high": round(hi_fence, 4),
                    "row_positions_1_based": [hit[0] + 1 for hit in hits[:_OUTLIER_MAX_LISTED_ROWS]],
                    "worst_value": round(hits[0][1], 4),
                }
            )
        if extreme_columns:
            extreme_columns.sort(key=lambda entry: (-entry["share"], entry["column"]))
            worst = extreme_columns[0]
            findings.append(
                DomainFinding(
                    finding_id="core_stat_extreme_points",
                    title="CORE Extreme-Point Review Screen (Tukey Far-Out Fence)",
                    severity="warning" if worst["share"] >= _OUTLIER_SYSTEMATIC_SHARE else "insight",
                    metric_name="extreme_point_count",
                    metric_value={
                        "columns": extreme_columns[:_OUTLIER_MAX_COLUMNS],
                        "fence": f"Q1 - {int(_OUTLIER_FENCE_IQR)}*IQR / Q3 + {int(_OUTLIER_FENCE_IQR)}*IQR (Tukey far-out)",
                        "systematic_share_threshold": _OUTLIER_SYSTEMATIC_SHARE,
                        "min_rows": _OUTLIER_MIN_ROWS,
                        "screen_basis": "review-only: never blocking, never an automatic drop",
                    },
                    interpretation=(
                        f"{len(extreme_columns)} numeric column(s) carry points beyond the Tukey far-out fence: "
                        f"'{worst['column']}' has {worst['count']} of {worst['share']:.1%} beyond "
                        f"[{worst['fence_low']:g}, {worst['fence_high']:g}] (worst value {worst['worst_value']:g} at "
                        f"row position {worst['row_positions_1_based'][0]}). The Ames reality check (KC1) measured "
                        f"these surfacing nowhere: the famous GrLivArea outliers (Ids 524, 1299) were 'flagged by "
                        f"NOTHING' while winning workflows remove them. This finding names review candidates only - "
                        f"a legitimate extreme (the $755K mansion) and a data error look identical to a fence."
                    ),
                    recommended_action=(
                        "Review the named rows before fitting: confirm whether each far-out point is a data error, a "
                        "sentinel-style contamination, or a legitimate extreme (the KC1 winners removed 5 identified "
                        "points). Never drop blindly - if removal is justified, record it as a versioned prep action "
                        "and refit, reporting both with and without the flagged rows so the effect is measured; "
                        "prefer robust metrics and the tool's regularized candidates, which tolerate heavy tails "
                        "better than dropping rows by reflex."
                    ),
                    affected_columns=[entry["column"] for entry in extreme_columns[:5]],
                )
            )

    # 9e. CORE: convention-aware sentinel screen (Fix wave 7, KC14 Porto —
    # the −1=missing convention; REWORKED wave 8 batch B after the W4-B
    # real-Porto re-run measured the wave-7 form FAIL on real data: only
    # 2/13 carriers clear a >20% per-column bar — 69.09% and 44.78%;
    # ps_reg_03 misses at 18.10%; the remaining 10 sit below 20% each). See
    # the constants block (_SENTINEL_CONVENTION_MIN_SHARE) for the full
    # rationale. VALUE-CENTRIC rule: the SAME out-of-band marker value
    # appearing in >=3 columns at >=1% share each — the value's cross-column
    # presence is the convention signal, not any column's dominance. Once a
    # value fires, EVERY out-of-band carrier joins the finding at any nonzero
    # share (Porto's ps_car_12 carries exactly one −1 cell and is still a
    # carrier), so the finding names the value, every carrier and the total
    # affected-cell share (KC14 Porto's measured shape: 13 carriers, 846,458
    # cells, one at 69.1%). The metric_value column list caps at 16 (the
    # existing convention): a 13-carrier Porto fits whole, and a bigger
    # convention names 16 + counts the rest in the message. The per-column
    # screens (9/9b) stay untouched and fire independently — Porto's carriers
    # sit inside their bounded-integer-scale guard, which is the measured
    # miss this screen exists to close.
    if rows and max(len(rows), profile.row_count) >= _SENTINEL_MIN_ROWS:
        convention_members: dict[float, list[dict[str, Any]]] = {}
        convention_witnesses: dict[float, int] = {}
        for col in profile.columns:
            if col.dtype != "numeric" or col.name in target_col_names:
                continue
            if col.dtype == "identifier" or "identifier" in col.semantic_tags:
                continue
            numbers = [
                value
                for row in rows
                if (value := parse_dirty_numeric(row.get(col.name))) is not None
            ]
            if len(numbers) < _SENTINEL_MIN_ROWS:
                continue
            counts = Counter(numbers)
            distinct = sorted(counts)
            # Every distinct value is a candidate (not only the argmax): a
            # column dominated by a legitimate 0 can still carry the −1
            # convention at 3%, and a below-1% column is still a carrier —
            # the >=1% bar (_SENTINEL_CONVENTION_MIN_SHARE) only decides
            # which columns may WITNESS the convention (the >=3 firing
            # witnesses), never which columns belong to it.
            for value, count in counts.items():
                share = count / len(numbers)
                if value == 0.0:
                    continue  # exact zeros stay with the zero-inflation screen (as in 9b)
                if len(distinct) < 2:
                    continue  # single-value column: no support to testify against
                # Support = the column's non-marker values (every copy of the
                # candidate removed); min/max read off the sorted distincts is
                # the same support the wave-7 form computed by list scan.
                low = distinct[1] if value == distinct[0] else distinct[0]
                high = distinct[-2] if value == distinct[-1] else distinct[-1]
                if value < 0.0:
                    # Negative marker family (−1 / −9 / day-offset): below the
                    # support, and either the support is non-negative (Porto,
                    # pdays, DAYS_*) or the marker clears a negative support
                    # by >= 2 steps — a bipolar −2..+2 agreement scale's
                    # extreme is adjacent to its own support and stays out.
                    if value >= low or (low < 0.0 and value > low - _SENTINEL_CONVENTION_GAP):
                        continue
                else:
                    # Positive marker family (999 / 96-98 / 365243): above the
                    # support top by >= 2 steps — binary high levels (0/1) and
                    # ordinal top steps are adjacent by construction.
                    if value <= high or value - high < _SENTINEL_CONVENTION_GAP - 1e-9:
                        continue
                convention_members.setdefault(value, []).append(
                    {
                        "column": col.name,
                        "share": round(share, 4),
                        "rows": len(numbers),
                        "cells": count,
                    }
                )
                if share >= _SENTINEL_CONVENTION_MIN_SHARE:
                    convention_witnesses[value] = convention_witnesses.get(value, 0) + 1
        conventions = [
            (value, members)
            for value, members in convention_members.items()
            if convention_witnesses.get(value, 0) >= _SENTINEL_CONVENTION_MIN_COLUMNS
        ]
        conventions.sort(key=lambda item: (-len(item[1]), item[0]))
        for value, members in conventions:
            members.sort(key=lambda entry: (-entry["share"], entry["column"]))
            convention_columns = [entry["column"] for entry in members]
            witnesses = convention_witnesses.get(value, 0)
            # Scope cap (the existing 16-entry convention): a 13-carrier
            # Porto fits whole; a bigger convention names 16 here and counts
            # the rest in the interpretation below.
            displayed = convention_columns[:16]
            more_columns = len(convention_columns) - len(displayed)
            more_text = f" (+{more_columns} more)" if more_columns else ""
            total_cells = sum(entry["rows"] for entry in members)
            affected_cells = sum(entry["cells"] for entry in members)
            affected_share = affected_cells / total_cells if total_cells else 0.0
            witness_text = (
                f"{witnesses} of them at >=1% of their rows each, the rest carry "
                f"the same marker below that bar"
                if witnesses < len(members)
                else f"all {witnesses} at >=1% of their rows each"
            )
            findings.append(
                DomainFinding(
                    finding_id="core_stat_sentinel_convention",
                    title="CORE Convention-Aware Sentinel Screen (Cross-Column Marker Value)",
                    severity="warning",
                    metric_name="sentinel_convention_columns",
                    metric_value={
                        "convention_value": value,
                        "columns": members[:16],
                        "column_count": len(members),
                        "witness_column_count": witnesses,
                        "affected_cells": affected_cells,
                        "affected_cell_share": round(affected_share, 4),
                        "min_share": _SENTINEL_CONVENTION_MIN_SHARE,
                        "min_columns": _SENTINEL_CONVENTION_MIN_COLUMNS,
                        "screen_basis": (
                            "cross-column value convention: one out-of-band marker "
                            "value at >=1% share in >=3 columns (negative below the "
                            "support, or >=2 steps above it); every out-of-band "
                            "carrier joins the finding — the VALUE's presence is "
                            "the signal, not each column's dominance"
                        ),
                    },
                    interpretation=(
                        f"{len(members)} numeric columns share one sentinel convention: the "
                        f"value {value:g} appears as an OUT-OF-BAND marker in every one of "
                        f"{', '.join(displayed)}{more_text} — "
                        f"{affected_cells} cells, {affected_share:.1%} of the convention "
                        f"columns' values ({witness_text}). KC14 measured this exact whiff "
                        f"on Porto Seguro: the famous −1=missing convention (13 carrier "
                        f"columns, 846,458 cells, one at 69.1%) was flagged on 2 columns "
                        f"only (1 real −1 cell + 1 zero-cell), MISSING 12/13 carriers — "
                        f"and the wave-7 form of THIS screen whiffed on the real data too "
                        f"(W4-B Porto re-run: only 2/13 carriers clear a >20% per-column "
                        f"bar — 69.09% and 44.78%; ps_reg_03 misses at 18.10%; the "
                        f"remaining 10 sit below 20% each) — a convention marker is a "
                        f"DATASET-level fact about the VALUE's cross-column presence, "
                        f"not each column's dominance, and the per-column screens are "
                        f"structurally blind to it (Porto's carriers are small-integer "
                        f"columns inside every per-column guard)."
                    ),
                    recommended_action=(
                        f"Confirm the {value:g} convention with the data dictionary / data "
                        f"owner (Porto's −1=missing, GMSC's 96/98 delinquency markers and "
                        f"HPSA's 999.99 defaults are the classic families); if it encodes "
                        f"'unknown', recode it to explicit nulls plus missingness indicators "
                        f"on ALL {len(members)} carrier columns — the registered "
                        f"sentinel_to_null prep action proposes exactly that with {value:g} "
                        f"pre-filled — and never let the marker coerce a numeric gate input "
                        f"(see coerce_numeric_values and the fail-loud gate policy)."
                    ),
                    affected_columns=convention_columns,
                )
            )

    # 9f. CORE: row-level synthetic-row signature screen (Fix wave 7, KC14
    # CTP + KC3 — the row-level form of the panel's rejected column-level
    # uniqueness screen). For each row, count how many of its values are
    # unique within their column (the "unique-hit count"); synthetic rows
    # generated from the real rows' value pools carry near-zero hits against
    # a normal cluster of uniqueness-rich rows. Two modes, one finding:
    # (a) single table — >=5% of rows at <=1 hits with uniqueness-carrying
    #     terrain (a normal cluster whose median row holds >= max(3, 25% of
    #     screened columns) unique values — the KC3 2016 control, with 22.82%
    #     zero-hit rows but only ~2.6 mean hits, stays silent);
    # (b) declared partitions (profile.metadata[TRAIN_TEST_PARTITION_COLUMN_
    #     KEY] names a marker column) — a >=10pp low-hit-share shift between
    #     the train and test sides, the suspect side named. Advisory WARNING,
    #     never blocking; the target, identifier-role and partition-marker
    #     columns are never screened.
    if len(rows) >= _SYNTHETIC_ROW_MIN_ROWS:
        declared_partition = (profile.metadata or {}).get(TRAIN_TEST_PARTITION_COLUMN_KEY)
        partition_col = (
            declared_partition if isinstance(declared_partition, str) and declared_partition else None
        )
        screened: list[tuple[str, dict[Any, int]]] = []
        for col in profile.columns:
            if col.name in target_col_names or col.name == partition_col:
                continue
            if col.dtype == "identifier" or "identifier" in col.semantic_tags:
                continue
            counts: dict[Any, int] = {}
            for row in rows:
                v = row.get(col.name)
                if _is_null(v):
                    continue
                key = _stable_key(v)
                counts[key] = counts.get(key, 0) + 1
            if len(counts) < 2:
                continue  # constant column: cannot give anyone a unique hit
            screened.append((col.name, counts))
        if len(screened) >= _SYNTHETIC_ROW_MIN_COLUMNS:
            hits = [0] * len(rows)
            for col_name, counts in screened:
                for i, row in enumerate(rows):
                    v = row.get(col_name)
                    if _is_null(v):
                        continue
                    if counts[_stable_key(v)] == 1:
                        hits[i] += 1
            low_rows = sum(1 for h in hits if h <= _SYNTHETIC_ROW_LOW_HITS)
            low_share = low_rows / len(rows)
            normal_hit_values = [h for h in hits if h > _SYNTHETIC_ROW_LOW_HITS]
            terrain_bar = max(
                _SYNTHETIC_ROW_NORMAL_MIN_HITS,
                _SYNTHETIC_ROW_NORMAL_HIT_SHARE * len(screened),
            )
            pooled_median = _median(normal_hit_values)
            terrain_pooled = pooled_median is not None and pooled_median >= terrain_bar

            partition_detail: dict[str, Any] | None = None
            terrain = terrain_pooled
            shift_fires = False
            if partition_col is not None:
                markers: dict[str, int] = {}
                for row in rows:
                    marker = row.get(partition_col)
                    if _is_null(marker):
                        continue
                    text = str(marker).strip()
                    if text:
                        markers[text] = markers.get(text, 0) + 1
                train_marker = test_marker = None
                if len(markers) == 2:
                    lowered = {marker: marker.lower() for marker in markers}
                    train_side = [m for m in markers if "train" in lowered[m]]
                    test_side = [
                        m
                        for m in markers
                        if any(token in lowered[m] for token in ("test", "eval", "holdout", "oos"))
                    ]
                    if len(train_side) == 1 and len(test_side) == 1 and train_side[0] != test_side[0]:
                        train_marker, test_marker = train_side[0], test_side[0]
                    else:
                        # Two anonymous markers: deterministic fallback order.
                        ordered = sorted(markers)
                        train_marker, test_marker = ordered[0], ordered[1]
                if (
                    train_marker is not None
                    and markers.get(train_marker, 0) >= _SYNTHETIC_ROW_PARTITION_MIN_ROWS
                    and markers.get(test_marker, 0) >= _SYNTHETIC_ROW_PARTITION_MIN_ROWS
                ):
                    side_stats: dict[str, dict[str, Any]] = {}
                    for side, marker in (("train", train_marker), ("test", test_marker)):
                        side_hits = [
                            hits[i]
                            for i, row in enumerate(rows)
                            if not _is_null(row.get(partition_col))
                            and str(row.get(partition_col)).strip() == marker
                        ]
                        side_low = sum(1 for h in side_hits if h <= _SYNTHETIC_ROW_LOW_HITS)
                        side_normal = [h for h in side_hits if h > _SYNTHETIC_ROW_LOW_HITS]
                        side_median = _median(side_normal)
                        side_stats[side] = {
                            "rows": len(side_hits),
                            "marker": marker,
                            "low_hit_rows": side_low,
                            "low_hit_share": (round(side_low / len(side_hits), 4) if side_hits else 0.0),
                            "normal_median_hits": (round(side_median, 2) if side_median is not None else None),
                        }
                    if any((s["normal_median_hits"] or 0.0) >= terrain_bar for s in side_stats.values()):
                        terrain = True  # the real-data side testifies even when the pooled median drowns
                    shift = side_stats["test"]["low_hit_share"] - side_stats["train"]["low_hit_share"]
                    suspect, other_side = ("test", "train") if shift >= 0 else ("train", "test")
                    shift_fires = (
                        abs(shift) >= _SYNTHETIC_ROW_PARTITION_SHIFT
                        and side_stats[suspect]["low_hit_share"] >= _SYNTHETIC_ROW_LOW_SHARE
                    )
                    if shift_fires:
                        partition_detail = {
                            "partition_column": partition_col,
                            "train_marker": train_marker,
                            "test_marker": test_marker,
                            "train": side_stats["train"],
                            "test": side_stats["test"],
                            "low_share_shift": round(shift, 4),
                            "suspect_partition": suspect,
                        }
            modes: list[str] = []
            if low_share >= _SYNTHETIC_ROW_LOW_SHARE and terrain:
                modes.append("single_table")
            if shift_fires and terrain:
                modes.append("partition_shift")
            if modes:
                partition_note = ""
                if partition_detail is not None:
                    partition_note = (
                        f" Declared partition '{partition_detail['partition_column']}': the "
                        f"{partition_detail['suspect_partition']} side carries "
                        f"{partition_detail[partition_detail['suspect_partition']]['low_hit_share']:.1%} "
                        f"low-hit rows vs "
                        f"{partition_detail[other_side]['low_hit_share']:.1%} on the "
                        f"{other_side} side (shift "
                        f"{partition_detail['low_share_shift']:+.1%})."
                    )
                findings.append(
                    DomainFinding(
                        finding_id="core_stat_synthetic_row_signature",
                        title="CORE Row-Level Synthetic-Row Signature Screen (Unique-Hit Count)",
                        severity="warning",
                        metric_name="synthetic_row_signature",
                        metric_value={
                            "low_hit_rows": low_rows,
                            "low_hit_share": round(low_share, 4),
                            "rows_screened": len(rows),
                            "columns_screened": len(screened),
                            "normal_cluster_median_unique_hits": (
                                round(pooled_median, 2) if pooled_median is not None else None
                            ),
                            "normal_cluster_threshold": round(terrain_bar, 4),
                            "low_hit_threshold": _SYNTHETIC_ROW_LOW_HITS,
                            "low_share_threshold": _SYNTHETIC_ROW_LOW_SHARE,
                            "modes": modes,
                            "partition_analysis": partition_detail,
                            "screen_basis": (
                                "row-level value signature: per-row count of within-column-unique "
                                "values — KC3's rejected column-level uniqueness screen, row form"
                            ),
                        },
                        interpretation=(
                            f"{low_rows} rows ({low_share:.1%}) show a synthetic-row signature — "
                            f"near-zero within-column unique values (<= {_SYNTHETIC_ROW_LOW_HITS} "
                            f"unique hits across {len(screened)} screened columns, against a normal "
                            f"cluster at "
                            f"{round(pooled_median, 2) if pooled_median is not None else 0:g} median "
                            f"hits). If a test set shares this artifact, models may learn "
                            f"data-generation artifacts rather than signal. KC14 measured the "
                            f"positive on Santander CTP: 50.00% of test rows have ZERO unique "
                            f"values, perfectly separable at AUROC 1.0000 by a row-level "
                            f"unique-hit count while the max column-wise deviation was +0.0096 — "
                            f"invisible to every column-based screen — and the plain count "
                            f"features alone were worth +0.01236 AUC (0.893 -> 0.906); "
                            f"psilogram's winner-side confession: the signal is 'of little or no "
                            f"value to Santander' — a data-preparation artifact, not deployment "
                            f"value. KC3's panel rejected the COLUMN-level uniqueness screen; this "
                            f"is the ROW-level form, and the kill test now reads: the 2016 "
                            f"control stays silent (22.82% zero-hit rows but mean unique-hits "
                            f"per row 2.64 vs 2.65 across partitions — no uniqueness-carrying "
                            f"terrain, no shift), the 2019 positive fires (50.00%)."
                            + partition_note
                        ),
                        recommended_action=(
                            "Confirm the generation process with the data owner / competition "
                            "documentation before trusting validation numbers on this table: rows "
                            "whose values all repeat within their columns are consistent with "
                            "synthetic generation from the real rows' value pools. Quantify the "
                            "artifact explicitly — add the row-level unique-hit count as a feature "
                            "(KC14 CTP: +0.01236 AUC from plain count features, 0.893 -> 0.906) "
                            "when the scoring partition shares the artifact, and report metrics "
                            "with and without the synthetic-looking rows; if the scoring partition "
                            "does NOT share it, exclude or down-weight those rows from validation "
                            "estimates. Advisory only — never blocking."
                        ),
                        affected_columns=[],
                    )
                )

    # 10. CORE: small-n instability advisory (Fix wave 5, KC10 Part 2 — the
    # DOI gauntlet). On the 250x300 Don't Overfit! II run, 50 sealed rows and
    # a 300-feature matrix fired NOTHING anywhere — "no small-n instability
    # screens at all (grep-confirmed)" and "no wide-tiny guidance
    # (n_features > n_rows -> linear-first)" — while the sealed AUC 0.72049
    # carried a CI of [0.562, 0.863]: honestly bounded, but nothing told the
    # operator the bounds were the story. At check time no sealed partition
    # exists yet, so the honest analog of "sealed support < 50 rows" is the
    # whole labeled support: a fit partition under 50 rows cannot carve a
    # 50-row holdout. Three tiers, advisory only — warning/insight, NEVER
    # blocking: (a) labeled support < 50 rows; (b) any estimated class < 20
    # rows; (c) n_features > n_rows — wide-tiny, where capacity control IS
    # the model and the regularized-linear-first recommendation applies
    # (DOI measured it: brier selection rejected the memorizing GBM and the
    # linear candidate sealed +0.083 AUC better). Guarded at the usual 25-row
    # tier: the 4-20 row benchmark fixtures stay silent by convention.
    if target_col_names and n_local_rows >= _SMALL_N_MIN_ROWS:
        n_total_rows = max(profile.row_count, len(rows))
        feature_count = sum(
            1
            for c in profile.columns
            if c.name not in set(target_col_names)
            and c.dtype != "identifier"
            and "identifier" not in c.semantic_tags
        )
        tiers: list[str] = []
        tier_detail: dict[str, Any] = {}
        if n_total_rows < _SMALL_N_MIN_LABELED_ROWS:
            tiers.append("labeled_support")
            tier_detail["labeled_support"] = {
                "labeled_rows": n_total_rows,
                "threshold": _SMALL_N_MIN_LABELED_ROWS,
            }
        if feature_count > n_total_rows:
            tiers.append("wide_tiny")
            tier_detail["wide_tiny"] = {"features": feature_count, "rows": n_total_rows}
        class_detail: dict[str, Any] = {}
        if rows:
            for t_col in target_col_names:
                col_schema = next((c for c in profile.columns if c.name == t_col), None)
                if (
                    col_schema is None
                    or not col_schema.unique_count
                    or col_schema.unique_count > _SMALL_N_MAX_CLASSES
                ):
                    continue  # beyond the cap a target column is free text / continuous
                counts: Counter[Any] = Counter()
                saw_non_numeric = False
                for row in rows:
                    raw = row.get(t_col)
                    if not isinstance(row, dict) or _is_null(raw):
                        continue
                    counts[_stable_key(raw)] += 1
                    if not saw_non_numeric and parse_dirty_numeric(raw) is None:
                        saw_non_numeric = True
                if len(counts) < 2:
                    continue
                if not saw_non_numeric and col_schema.unique_count > _SMALL_N_NUMERIC_CLASS_MAX:
                    # A numeric column with > 12 distinct values is a
                    # regression/count target, not classes — per-class support
                    # is meaningless for it (the Ames SalePrice shape).
                    continue
                smallest_key, smallest_count = min(
                    counts.items(), key=lambda kv: (kv[1], repr(kv[0]))
                )
                extrapolated = n_total_rows > len(rows) and len(rows) > 0
                estimate = (
                    round(smallest_count * n_total_rows / len(rows)) if extrapolated else smallest_count
                )
                if estimate < _SMALL_N_MIN_CLASS_ROWS:
                    if "tiny_class" not in tiers:
                        tiers.append("tiny_class")
                    class_detail = {
                        "target": t_col,
                        "smallest_class": smallest_key if isinstance(smallest_key, str) else repr(smallest_key),
                        "smallest_class_rows": estimate,
                        "extrapolated_from_sample": extrapolated,
                        "classes": col_schema.unique_count,
                    }
        if tiers:
            severity = (
                "warning" if ("labeled_support" in tiers or "wide_tiny" in tiers) else "insight"
            )
            findings.append(
                DomainFinding(
                    finding_id="core_stat_small_n_instability",
                    title="CORE Small-N Instability Advisory (Wide-Tiny / Tiny-Support / Tiny-Class)",
                    severity=severity,
                    metric_name="small_n_support",
                    metric_value={
                        "labeled_rows": n_total_rows,
                        "features": feature_count,
                        "tiers": tiers,
                        "tier_detail": tier_detail,
                        "class_detail": class_detail or None,
                        "thresholds": {
                            "min_rows_guard": _SMALL_N_MIN_ROWS,
                            "min_labeled_rows": _SMALL_N_MIN_LABELED_ROWS,
                            "min_class_rows": _SMALL_N_MIN_CLASS_ROWS,
                        },
                        "screen_basis": "advisory only — small n is a fact to plan around, never a blocker",
                    },
                    interpretation=(
                        f"This labeled dataset is small-n ({tiers}: {n_total_rows} labeled rows, "
                        f"{feature_count} feature columns"
                        + (
                            f"; smallest class carries ~{class_detail['smallest_class_rows']} rows"
                            if class_detail
                            else ""
                        )
                        + "). KC10 measured the regime on the Don't Overfit! II gauntlet (250 rows, "
                        f"300 features, 50 sealed rows): nothing fired anywhere — 'no small-n "
                        f"instability screens at all' — while the sealed AUC 0.72049 carried a CI "
                        f"of [0.562, 0.863]: noisy at n=50, honestly bounded, but nothing advised "
                        f"the operator that the bounds were the story."
                    ),
                    recommended_action=(
                        (
                            "Wide-tiny (n_features > n_rows): go regularized-linear-first — "
                            "capacity control IS the model here; KC10's DOI run measured the "
                            "pool's selection doing exactly that (brier selection rejected the "
                            "memorizing GBM, train AUC 1.0, and the linear candidate sealed "
                            "+0.083 AUC better). "
                            if "wide_tiny" in tiers
                            else ""
                        )
                        + (
                            "Labeled support under 50 rows means every sealed estimate will be "
                            "dominated by its interval: report CIs alongside every headline "
                            "metric and prefer pooled/stratified validation. "
                            if "labeled_support" in tiers
                            else ""
                        )
                        + (
                            "Class support under 20 rows means per-class metrics and calibrated "
                            "probabilities for that class are unstable; prefer stratified splits "
                            "and report per-class scores with their own intervals. "
                            if "tiny_class" in tiers
                            else ""
                        )
                        + "Advisory only — never blocking."
                    ),
                    affected_columns=[t for t in target_col_names[:5]],
                )
            )

    return findings

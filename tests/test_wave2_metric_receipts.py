"""Wave 2 evals batch, Items 1 + 2 — run-pinned metric receipts + answer deltas.

Item 1 (R5 #2, the "net sales ×6" case): certifying an answer PINS
``{metric_id, definition_hash, as_of (the data version — NOT a wall-clock),
data_hash}`` for every metric it used — zero registry, the pin is a
byproduct. The era-mixing detector flags a YoY-style window whose receipts
for one metric carry two definition hashes ("two definition eras in one
window", naming both hashes and both versions); the same definition across
versions stays silent. Receipts are timestamp-free and byte-identical on
replay.

Item 2 (R5 #11 / R2 #13): a certified answer re-run on a new as-of emits
the new receipts, the per-metric delta vs the old receipts (value change +
data-version movement), the era-mix check, and Wave 1's explain()
composition as the data-version diff — deterministic facts only, never
causal language, byte-identical on repeat.

Acceptance chains locked here:

* certify a revenue report on v3; v4 renames ``net_sales`` ->
  ``net_sales_ex_returns``; re-running the YoY answer with the renamed
  definition fires the era-mix flag with BOTH hashes and BOTH versions;
* the same definition across versions: silent;
* an analyst-certified "why did churn change" answer on v3 re-runs on v4
  deterministically with the receipt delta + explain() diff.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from studio.datalake import DataLake
from studio.mcp_server import StudioMCP, ToolArgumentError
from studio.metric_receipts import (
    answer_delta,
    certify_answer,
    definition_hash,
    detect_era_mixes,
    get_certificate,
    list_certificates,
    pin_metric,
)
from studio.receipts import full_content_hash

# ---------------------------------------------------------------------------
# fixtures: a small revenue lake (v1..v3 in the "net_sales" era, v4 renames)
# ---------------------------------------------------------------------------

D1 = "SELECT SUM(net_sales) AS net_sales FROM data"
D2 = "SELECT SUM(net_sales_ex_returns) AS net_sales FROM data"

CHURN_COUNT_SQL = "SELECT COUNT(*) AS churned_count FROM data WHERE churned = 1"
CHURN_RATE_SQL = "SELECT AVG(churned) AS churn_rate FROM data"


def _revenue_v3() -> list[dict]:
    return [{"month": month, "net_sales": 100.0 * month} for month in range(1, 13)]


def _revenue_v4() -> list[dict]:
    """v4 renames the column (net_sales -> net_sales_ex_returns) and moves values."""
    return [
        {"month": month, "net_sales_ex_returns": 120.0 * month} for month in range(1, 13)
    ]


def _seed_revenue(lake: DataLake) -> None:
    rows = _revenue_v3()
    lake.register_rows("revenue", rows)  # v1
    lake.save_version("revenue", rows)   # v2
    lake.save_version("revenue", rows)   # v3 — the certified as-of


def _seed_churn(lake: DataLake) -> None:
    rows = [{"customer": i, "churned": 1 if i % 4 == 0 else 0} for i in range(12)]
    lake.register_rows("churn", rows)  # v1
    lake.save_version("churn", rows)    # v2
    lake.save_version("churn", rows)    # v3: 3 churned of 12 (rate 0.25)


def _churn_v4() -> list[dict]:
    rows = [{"customer": i, "churned": 1 if i % 4 == 0 else 0} for i in range(12)]
    rows += [{"customer": 100 + i, "churned": 1 if i % 2 == 0 else 0} for i in range(8)]
    return rows  # 20 rows, 7 churned (rate 0.35)


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


@pytest.fixture()
def mcp(lake: DataLake, tmp_path: Path) -> StudioMCP:
    return StudioMCP(lake=lake, ingest_root=tmp_path)


def _call(mcp: StudioMCP, name: str, arguments: dict) -> dict:
    return json.loads(
        mcp._tools_call({"name": name, "arguments": arguments})["content"][0]["text"]
    )


def _canonical(report: dict) -> str:
    return json.dumps(report, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Item 1 — the four-field pin (pure) and the era-mix detector
# ---------------------------------------------------------------------------


def test_pin_metric_is_the_pure_four_field_pin() -> None:
    """{metric_id, definition_hash, as_of (data version), data_hash} — no
    timestamps, no lake access: the zero-config registry row."""
    receipt = pin_metric("net_sales", "SELECT 1", 3, "deadbeef")
    assert receipt == {
        "metric_id": "net_sales",
        "definition_hash": definition_hash("SELECT 1"),
        "as_of": 3,
        "data_hash": "deadbeef",
    }
    assert definition_hash("SELECT 1") == definition_hash("SELECT 1")
    assert definition_hash("SELECT 1") != definition_hash("SELECT 2")
    with pytest.raises(ValueError, match="metric_id"):
        pin_metric("", "SELECT 1", 3, "x")
    with pytest.raises(ValueError, match="definition_text"):
        pin_metric("m", "   ", 3, "x")
    with pytest.raises(ValueError, match="version must be an int"):
        pin_metric("m", "SELECT 1", "3", "x")


def test_detect_era_mixes_names_both_hashes_and_versions() -> None:
    """Two definition hashes for one metric in one window -> the deterministic
    flag, with the phrase, both hashes and both versions."""
    left = {"metric_id": "net_sales", "definition_hash": "a" * 64, "as_of": 3}
    right = {"metric_id": "net_sales", "definition_hash": "b" * 64, "as_of": 4}
    (flag,) = detect_era_mixes([left, right])
    assert flag["metric_id"] == "net_sales"
    assert "two definition eras in one window" in flag["message"]
    assert flag["eras"] == [
        {"definition_hash": "a" * 64, "versions": [3]},
        {"definition_hash": "b" * 64, "versions": [4]},
    ]
    assert "a" * 12 in flag["message"] and "b" * 12 in flag["message"]
    assert "v3" in flag["message"] and "v4" in flag["message"]


def test_same_definition_across_versions_is_silent() -> None:
    receipts = [
        {"metric_id": "net_sales", "definition_hash": "a" * 64, "as_of": 3},
        {"metric_id": "net_sales", "definition_hash": "a" * 64, "as_of": 4},
    ]
    assert detect_era_mixes(receipts) == []
    # different metrics with different definitions are NOT an era mix — the
    # era is per business concept (metric_id), not per answer
    assert detect_era_mixes([
        {"metric_id": "churn", "definition_hash": "a" * 64, "as_of": 3},
        {"metric_id": "revenue", "definition_hash": "b" * 64, "as_of": 3},
    ]) == []


def test_detect_era_mixes_counts_three_eras_deterministically() -> None:
    receipts = [
        {"metric_id": "m", "definition_hash": "c" * 64, "as_of": 5},
        {"metric_id": "m", "definition_hash": "a" * 64, "as_of": 3},
        {"metric_id": "m", "definition_hash": "a" * 64, "as_of": 4},
        {"metric_id": "m", "definition_hash": "b" * 64, "as_of": 6},
    ]
    (flag,) = detect_era_mixes(receipts)
    assert "three definition eras in one window" in flag["message"]
    assert flag["eras"] == [
        {"definition_hash": "a" * 64, "versions": [3, 4]},
        {"definition_hash": "b" * 64, "versions": [6]},
        {"definition_hash": "c" * 64, "versions": [5]},
    ]


# ---------------------------------------------------------------------------
# Item 1 — certify: the pin as a byproduct
# ---------------------------------------------------------------------------


def test_certify_answer_pins_every_metric_with_recomputed_values(lake: DataLake) -> None:
    _seed_revenue(lake)
    certificate = certify_answer(
        lake, "revenue", "q3_revenue",
        [{"metric_id": "net_sales", "definition": D1, "value": 7800.0}],
        version=3,
    )
    assert certificate["version"] == 3
    (entry,) = certificate["metrics"]
    assert entry["value"] == 7800.0  # recomputed through the sandbox
    assert entry["declared_value"] == 7800.0
    receipt = entry["receipt"]
    assert set(receipt) == {"metric_id", "definition_hash", "as_of", "data_hash"}
    assert receipt == {
        "metric_id": "net_sales",
        "definition_hash": definition_hash(D1),
        "as_of": 3,  # the data version — never a wall-clock
        "data_hash": full_content_hash(lake, "revenue", 3),
    }
    assert certificate["era_mixes"] == []
    # stored, retrievable, one certificate of record
    assert get_certificate(lake, "revenue", "q3_revenue") == certificate
    assert list_certificates(lake, "revenue") == [certificate]


def test_certify_answer_supports_yoy_legs_pinned_to_earlier_versions(lake: DataLake) -> None:
    """A YoY answer may pin one metric at two data versions (the legs); the
    era check runs over the certificate's own window."""
    _seed_revenue(lake)
    legs = [
        {"metric_id": "net_sales", "definition": D1, "version": 2},
        {"metric_id": "net_sales", "definition": D1, "version": 3},
    ]
    certificate = certify_answer(lake, "revenue", "yoy", legs, version=3)
    assert [(m["receipt"]["as_of"]) for m in certificate["metrics"]] == [2, 3]
    assert certificate["era_mixes"] == []  # same definition: silent


def test_certify_answer_flags_a_mixed_era_window_at_certify_time(lake: DataLake) -> None:
    """A YoY answer whose legs were computed under DIFFERENT definitions (the
    v2 leg on the old column, the v3 leg on its rename) is flagged AT
    CERTIFY TIME — the window mixes two definition eras before any re-run."""
    lake.register_rows("ledger", [{"sales": 100.0}])        # v1
    lake.save_version("ledger", [{"sales": 150.0}])          # v2: the "sales" era
    lake.save_version("ledger", [{"net_sales": 200.0}])     # v3: renamed column
    mixed = certify_answer(lake, "ledger", "yoy_mixed", [
        {"metric_id": "revenue", "definition": "SELECT SUM(sales) AS revenue FROM data",
         "version": 2},
        {"metric_id": "revenue", "definition": "SELECT SUM(net_sales) AS revenue FROM data",
         "version": 3},
    ], version=3)
    (flag,) = mixed["era_mixes"]
    assert "two definition eras in one window" in flag["message"]
    assert flag["eras"] == [
        {"definition_hash": definition_hash("SELECT SUM(sales) AS revenue FROM data"),
         "versions": [2]},
        {"definition_hash": definition_hash("SELECT SUM(net_sales) AS revenue FROM data"),
         "versions": [3]},
    ]


def test_certify_answer_refuses_what_cannot_be_certified(lake: DataLake) -> None:
    _seed_revenue(lake)
    with pytest.raises(ValueError, match="does not match the recomputed value"):
        certify_answer(lake, "revenue", "bad", [
            {"metric_id": "net_sales", "definition": D1, "value": 999.0},
        ], version=3)
    with pytest.raises(ValueError, match="not runnable on v3"):
        certify_answer(lake, "revenue", "bad", [
            {"metric_id": "net_sales", "definition": "SELECT missing_col FROM data"},
        ], version=3)
    with pytest.raises(ValueError, match="pinned twice"):
        certify_answer(lake, "revenue", "bad", [
            {"metric_id": "net_sales", "definition": D1},
            {"metric_id": "net_sales", "definition": D1},
        ], version=3)
    with pytest.raises(ValueError, match="later than the certified version"):
        certify_answer(lake, "revenue", "bad", [
            {"metric_id": "net_sales", "definition": D1, "version": 4},
        ], version=3)
    assert get_certificate(lake, "revenue", "bad") is None  # nothing was stored


def test_recertifying_replaces_the_certificate_of_record(lake: DataLake) -> None:
    _seed_revenue(lake)
    certify_answer(lake, "revenue", "yoy", [{"metric_id": "net_sales", "definition": D1}],
                   version=3)
    lake.save_version("revenue", _revenue_v4())  # D1 still runs? no — renamed column
    # re-certify with the renamed-era definition on v4: the re-run window
    # spans the previous certificate (v3, hash(D1)) and the new pin (v4,
    # hash(D2)) — the era flag is STORED on the new certificate of record
    second = certify_answer(lake, "revenue", "yoy", [
        {"metric_id": "net_sales", "definition": D2},
    ], version=4)
    (flag,) = second["era_mixes"]
    assert "two definition eras in one window" in flag["message"]
    assert flag["eras"] == [
        {"definition_hash": definition_hash(D1), "versions": [3]},
        {"definition_hash": definition_hash(D2), "versions": [4]},
    ]
    stored = list_certificates(lake, "revenue")
    assert len(stored) == 1 and stored[0]["version"] == 4  # replaced, not appended


# ---------------------------------------------------------------------------
# Item 1 acceptance — the net_sales -> net_sales_ex_returns era mix
# ---------------------------------------------------------------------------


def test_yoy_rerun_across_a_definition_rename_fires_the_era_mix_flag(lake: DataLake) -> None:
    """THE acceptance: certify a revenue report on v3; v4 renames
    net_sales -> net_sales_ex_returns; re-running the YoY answer with the
    renamed definition fires the flag with BOTH hashes; re-running with the
    SAME definition is silent (but reports the un-runnable leg)."""
    _seed_revenue(lake)
    certify_answer(lake, "revenue", "yoy_revenue", [
        {"metric_id": "net_sales", "definition": D1, "value": 7800.0},
    ], version=3)
    lake.save_version("revenue", _revenue_v4())

    # the YoY re-run on the renamed era: the window spans v3 (hash(D1)) and
    # v4 (hash(D2)) -> the deterministic era-mix flag
    delta = answer_delta(lake, "revenue", "yoy_revenue", to_version=4,
                         metric_definitions=[{"metric_id": "net_sales", "definition": D2}])
    (flag,) = delta["era_mixes"]
    assert flag["metric_id"] == "net_sales"
    assert "two definition eras in one window" in flag["message"]
    assert definition_hash(D1)[:12] in flag["message"]
    assert definition_hash(D2)[:12] in flag["message"]
    assert "v3" in flag["message"] and "v4" in flag["message"]
    assert flag["eras"] == [
        {"definition_hash": definition_hash(D1), "versions": [3]},
        {"definition_hash": definition_hash(D2), "versions": [4]},
    ]
    # the movement itself is pinned too: value 7800 -> 9360 on the new era
    (entry,) = delta["metrics"]
    assert entry["from"]["value"] == 7800.0
    assert entry["to"]["value"] == 9360.0
    assert entry["value_delta"] == 1560.0

    # the pure replay (same definition, new as-of): silent — and honest about
    # the leg that no longer runs (the rename IS the movement evidence)
    replay = answer_delta(lake, "revenue", "yoy_revenue", to_version=4)
    assert replay["era_mixes"] == []
    (entry,) = replay["metrics"]
    assert entry["to"]["definition_hash"] == definition_hash(D1)
    assert entry["to"]["value"] is None
    assert entry["note"].startswith("definition not runnable on v4")


def test_same_definition_across_versions_stays_silent(lake: DataLake) -> None:
    _seed_revenue(lake)
    certify_answer(lake, "revenue", "q3", [
        {"metric_id": "net_sales", "definition": D1, "value": 7800.0},
    ], version=3)
    lake.save_version("revenue", [*_revenue_v3(), {"month": 13, "net_sales": 1300.0}])
    delta = answer_delta(lake, "revenue", "q3")  # default as-of = latest (v4)
    assert delta["era_mixes"] == []
    (entry,) = delta["metrics"]
    assert entry["to"]["value"] == 9100.0
    assert entry["value_delta"] == 1300.0
    assert entry["value_changed"] is True
    assert entry["from"]["data_hash"] != entry["to"]["data_hash"]
    assert entry["from"]["as_of"] == 3 and entry["to"]["as_of"] == 4


def test_certified_receipts_are_timestamp_free_and_byte_identical_on_replay(
    tmp_path: Path,
) -> None:
    """The determinism contract: no wall-clock anywhere in the stored
    artifact; replaying the same certify sequence in a fresh lake reproduces
    byte-identical certificates, and repeated deltas are byte-identical."""
    first, second = DataLake(root=tmp_path / "a"), DataLake(root=tmp_path / "b")
    for lake in (first, second):
        _seed_revenue(lake)
        certify_answer(lake, "revenue", "yoy_revenue", [
            {"metric_id": "net_sales", "definition": D1, "value": 7800.0},
        ], version=3)
        lake.save_version("revenue", _revenue_v4())
    left = (first._dataset_dir("revenue") / "answer_certificates.json").read_bytes()
    right = (second._dataset_dir("revenue") / "answer_certificates.json").read_bytes()
    assert left == right
    text = left.decode("utf-8")
    assert "ran_at" not in text and "created_at" not in text and "saved_at" not in text

    override = [{"metric_id": "net_sales", "definition": D2}]
    delta_left = answer_delta(first, "revenue", "yoy_revenue", 4, override)
    delta_right = answer_delta(second, "revenue", "yoy_revenue", 4, override)
    assert _canonical(delta_left) == _canonical(delta_right)
    # and byte-identical on repeated re-runs of the SAME lake
    assert _canonical(delta_left) == _canonical(answer_delta(first, "revenue", "yoy_revenue", 4, override))


# ---------------------------------------------------------------------------
# Item 2 acceptance — "why did churn change", certified on v3, re-run on v4
# ---------------------------------------------------------------------------


def test_churn_answer_delta_emits_receipt_delta_and_explain_diff(lake: DataLake) -> None:
    """THE acceptance: an analyst-certified 'why did churn change' answer on
    v3 re-runs on v4 deterministically, emitting the receipt delta + the
    explain() diff; era-mixing flags any definition mismatch (none here)."""
    _seed_churn(lake)
    certificate = certify_answer(lake, "churn", "why_did_churn_change", [
        {"metric_id": "churned_count",
         "definition": CHURN_COUNT_SQL,
         "value": 3},
        {"metric_id": "churn_rate",
         "definition": CHURN_RATE_SQL,
         "value": 0.25},
    ], version=3)
    assert certificate["era_mixes"] == []

    lake.save_version("churn", _churn_v4())
    delta = answer_delta(lake, "churn", "why_did_churn_change")

    assert delta["from_version"] == 3 and delta["to_version"] == 4
    entries = {entry["metric_id"]: entry for entry in delta["metrics"]}
    count = entries["churned_count"]
    assert count["from"] == {
        "as_of": 3,
        "value": 3,
        "definition_hash": definition_hash(CHURN_COUNT_SQL),
        "data_hash": full_content_hash(lake, "churn", 3),
    }
    assert count["to"]["value"] == 7
    assert count["value_delta"] == 4 and count["value_changed"] is True
    rate = entries["churn_rate"]
    assert rate["from"]["value"] == 0.25
    assert rate["to"]["value"] == pytest.approx(0.35)
    assert rate["value_changed"] is True
    assert delta["era_mixes"] == []  # same definitions across versions: silent

    # the explain() composition is the data-version diff of the window
    assert delta["explain"]["dataset"] == "churn"
    assert delta["explain"]["rows"] == {"from": 12, "to": 20, "delta": 8}

    # deterministic: byte-identical on repeat (never LLM, never wall-clock)
    assert _canonical(delta) == _canonical(
        answer_delta(lake, "churn", "why_did_churn_change")
    )


def test_answer_delta_validation(lake: DataLake) -> None:
    _seed_churn(lake)
    certify_answer(lake, "churn", "why", [
        {"metric_id": "churned_count",
         "definition": "SELECT COUNT(*) AS n FROM data WHERE churned = 1"},
    ], version=3)
    with pytest.raises(ValueError, match="no certified answer"):
        answer_delta(lake, "churn", "never_certified")
    with pytest.raises(ValueError, match="must not be earlier"):
        answer_delta(lake, "churn", "why", to_version=2)
    with pytest.raises(ValueError, match="not part of certified answer"):
        answer_delta(lake, "churn", "why", metric_definitions=[
            {"metric_id": "unknown_metric", "definition": "SELECT 1"},
        ])


# ---------------------------------------------------------------------------
# MCP surface — certify_answer + answer_delta (receipt envelopes attached)
# ---------------------------------------------------------------------------

ENVELOPE_FIELDS = {"tool", "dataset", "version", "content_hash", "engine_fingerprint",
                   "gate_summary", "ran_at"}


def _assert_envelope(receipt: dict, tool: str, dataset: str,
                     version: int | None = None) -> None:
    assert set(receipt) == ENVELOPE_FIELDS, f"{tool}: {sorted(receipt)}"
    assert receipt["tool"] == tool
    assert receipt["dataset"] == dataset
    assert isinstance(receipt["version"], int) and receipt["version"] >= 1
    if version is not None:
        assert receipt["version"] == version


def test_mcp_certify_answer_and_answer_delta_carry_envelopes(mcp: StudioMCP) -> None:
    lake = mcp.tools.lake
    _seed_churn(lake)
    certified = _call(mcp, "certify_answer", {
        "name": "churn",
        "answer_id": "why",
        "version": 3,
        "metrics": [
            {"metric_id": "churned_count",
             "definition": "SELECT COUNT(*) AS n FROM data WHERE churned = 1",
             "value": 3},
        ],
    })
    _assert_envelope(certified["receipt"], "certify_answer", "churn", version=3)
    assert certified["version"] == 3
    assert certified["metrics"][0]["receipt"]["as_of"] == 3

    lake.save_version("churn", _churn_v4())
    delta = _call(mcp, "answer_delta", {"name": "churn", "answer_id": "why"})
    _assert_envelope(delta["receipt"], "answer_delta", "churn", version=4)
    (entry,) = delta["metrics"]
    assert entry["from"]["value"] == 3 and entry["to"]["value"] == 7
    assert entry["value_delta"] == 4
    assert delta["era_mixes"] == []
    assert delta["explain"]["rows"]["delta"] == 8

    # argument problems map to JSON-RPC -32602, never an internal error
    with pytest.raises(ToolArgumentError):
        mcp._tools_call({"name": "certify_answer", "arguments": {
            "name": "churn", "answer_id": "empty", "metrics": []}})
    with pytest.raises(ToolArgumentError):
        mcp._tool_answer_delta({"name": "churn", "answer_id": "unknown"})
    with pytest.raises(ToolArgumentError, match="does not match the recomputed value"):
        mcp._tool_certify_answer({"name": "churn", "answer_id": "bad", "metrics": [
            {"metric_id": "churned_count",
             "definition": "SELECT COUNT(*) AS n FROM data WHERE churned = 1",
             "value": 999}]})

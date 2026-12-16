"""Wave 12 Batch B1 — the Orient + Dictionary + Goal intake steps (Panel-3 gaps).

Targeted acceptance, one fix per section (the full suite runs remotely):

1. ``explore`` — the Orient CLI (audit gap #1: the engine was API-only,
   ``explore`` was an "invalid choice"). Section order per R1 §6.2; the
   "Look at (top 5 of the auto notes)" section and the Next-loop footer are
   DETERMINISTIC (same data -> byte-identical printout); ``--json`` passes
   the ExploreReport dict through; the sampled basis is disclosed honestly
   (``total_rows`` glue).
2. dictionary IMPORT (audit gap #4) — CSV / dbt manifest / YAML land as a
   version-attached sidecar, ``dict`` shows user definitions BESIDE the auto
   facts, and a ``do_not_use`` column gets the what_to_ignore EXCLUSION
   treatment in ``prep suggest`` with the user source CITED.
3. ``goal`` — the GOAL step (the owner's directive #4): intent recorded as a
   contract + a deterministic auto-feasibility verdict from explore's stats
   (R1 §4.3's table), at ingest (``--goal``) or standalone.
4. ``rate_by`` — the Interrogate primitive's TABLE/JSON layer (R1 §6.4):
   n/share/rate/lift per bin, n<5 suppression, the >0.95 leak marker,
   ``--time`` drift rows, and the questions log.
5. defaults byte-identity — no dictionary/goal state -> exactly today's
   output shapes (``dict --json`` keys pinned, no extra suggestions).

Fixtures are small synthetic tables (no network, no heavy deps); the flawed
banking shape (leak column + sentinels) is borrowed from
tests/test_studio_mcp_cli.py with enough rows for explore's signal screens.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import pytest

from studio import cli

pytest.importorskip("pandas", reason="explore's notebook layer is pandas-backed")


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _orders_rows(n: int = 240, seed: int = 7) -> list[dict]:
    """A compact orders table with the day-one checklist's full surface.

    order_id (unique key), customer_id (60 repeating entities), order_date
    (12 months, June thinned -> a monthly jump), amount (correlated with the
    target -> the strongest legitimate signal), channel (3 levels),
    bureau_score/bureau_age (co-missing, more often when churned -> MNAR),
    promo_code (mostly missing), refund_flag (a copy of the target -> the
    TOO-STRONG leak suspect), churned (binary, ~25%).
    """
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n):
        month = 1 + (i * 12) // n
        if month == 6 and rng.random() < 0.6:
            month = 7  # the June outage: ~60% of its rows re-dated -> a row-count jump
        amount = rng.lognormvariate(2.6, 0.7)
        churn = 1 if amount + rng.expovariate(1 / 4) > 16 else 0  # noisy threshold: a real but imperfect signal
        bureau_gap = i % 5 in (2, 3) or (churn == 1 and rng.random() < 0.5)
        rows.append({
            "order_id": i,
            "customer_id": f"C{i % 60}",
            "order_date": f"2025-{month:02d}-{1 + i % 27:02d}",
            "amount": round(amount, 2),
            "channel": rng.choice(["web", "app", "store"]),
            "bureau_score": None if bureau_gap else rng.randint(300, 850),
            "bureau_age": None if bureau_gap else rng.randint(1, 30),
            "promo_code": None if rng.random() < 0.7 else rng.choice(["SAVE", "VIP"]),
            "refund_flag": churn,
            "churned": churn,
        })
    return rows


@pytest.fixture()
def lake_root(tmp_path: Path) -> Path:
    return tmp_path / "lake"


@pytest.fixture()
def orders_csv(tmp_path: Path) -> Path:
    path = tmp_path / "orders.csv"
    fields = ["order_id", "customer_id", "order_date", "amount", "channel", "bureau_score",
              "bureau_age", "promo_code", "refund_flag", "churned"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_orders_rows())
    return path


@pytest.fixture()
def orders(lake_root: Path, orders_csv: Path, capsys) -> str:
    assert cli.main(["ingest", "--name", "orders", "--file", str(orders_csv),
                     "--target", "churned", "--root", str(lake_root)]) == 0
    capsys.readouterr()
    return "orders"


# ---------------------------------------------------------------------------
# 1) explore — the Orient step
# ---------------------------------------------------------------------------


def test_explore_cli_prints_the_canon_sections_deterministically(
    orders: str, lake_root: Path, capsys
) -> None:
    assert cli.main(["explore", "orders", "--json", "--target", "churned",
                     "--root", str(lake_root)]) == 0
    report = json.loads(capsys.readouterr().out)
    non_suspicious = next(signal["column"] for signal in report["signals"]
                          if not signal["suspicious"])
    outs = []
    for _ in range(2):
        assert cli.main(["explore", "orders", "--target", "churned", "--root", str(lake_root)]) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1]  # deterministic printout, byte-for-byte
    out = outs[0]
    # R1 §6.2 section order: packaging -> grain/entity/time -> target ->
    # signals (leak-flagged) -> missingness -> over time -> label noise ->
    # columns -> Look at (top 5) -> the Next-loop footer.
    assert out.index("rows × 10 columns") < out.index("Grain:")
    assert "one row per order_id (unique); 60 distinct customer_id" in out
    assert "Entity: customer_id repeats" in out
    assert "Time: order_date from 2025-01" in out
    assert "Target: binary, " in out
    assert "Strongest links to the target (alone):" in out
    assert "refund_flag" in out and "<- TOO STRONG: leak?" in out
    assert "Missingness:" in out and "MNAR" in out
    assert "Over time: 2025-06" in out
    assert "Columns (10): [kind | missing% | distinct | stats | flags]" in out
    assert "Look at (top 5 of the auto notes):" in out
    assert out.count("\n  1. ") == 1 and "\n  5. " in out
    footer = out[out.index("Next:"):]
    # the suggested --by is the strongest NON-suspicious signal (deterministic)
    assert f"studio rate_by orders --by {non_suspicious} --target churned" in footer
    assert "studio goal orders --target churned" in footer
    assert "studio check orders --target churned" in footer
    assert "profile_dashboard" in footer


def test_explore_json_passes_the_report_through(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["explore", "orders", "--json", "--root", str(lake_root)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["target"] == "churned"  # --json with no --target: the stored target
    assert report["primary_key"] == ["order_id"]
    assert report["analysed_rows"] == report["rows"] == 240  # small fixture: no sampling
    assert any(signal["suspicious"] for signal in report["signals"])


def test_explore_default_target_comes_from_the_stored_pin(
    orders: str, lake_root: Path, capsys
) -> None:
    assert cli.main(["explore", "orders", "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "Target: binary" in out  # ingest --target pinned churned


def test_explore_errors_are_friendly(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["explore", "ghost", "--root", str(lake_root)]) == 1
    assert "error:" in capsys.readouterr().err
    assert cli.main(["explore", "orders", "--target", "nope", "--root", str(lake_root)]) == 1
    assert "nope" in capsys.readouterr().err


def test_explore_total_rows_glue_discloses_the_lake_sample() -> None:
    """The scale-safe basis: the CLI passes the registry count, explore discloses it."""
    from studio import eda

    rows = _orders_rows(120)
    report = eda.explore(rows, target="churned", total_rows=120_000)
    assert report.rows == 120_000 and report.analysed_rows == 120
    assert "even sample of 120 rows" in report.grain  # grain carries the sampling note
    assert "(explored 120)" in str(report)
    with pytest.raises(ValueError):
        eda.explore(rows, target="churned", total_rows=10)  # total below the sample: caller bug


# ---------------------------------------------------------------------------
# 2) dictionary import (CSV / dbt manifest / YAML)
# ---------------------------------------------------------------------------


def _write_dict_csv(tmp_path: Path) -> Path:
    path = tmp_path / "dict.csv"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", "description", "role", "do_not_use", "tests"])
        writer.writerow(["refund_flag", "post-outcome refund marker", "do_not_use", "yes", "not_null"])
        writer.writerow(["amount", "funded order amount", "feature", "no", ""])
        writer.writerow(["not_in_data", "a column the dataset does not carry", "feature", "0", ""])
    return path


def test_dictionary_csv_import_lands_and_cites(
    orders_csv: Path, tmp_path: Path, lake_root: Path, capsys
) -> None:
    dictionary = _write_dict_csv(tmp_path)
    assert cli.main(["ingest", "--name", "orders", "--file", str(orders_csv), "--target", "churned",
                     "--dictionary", str(dictionary), "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "imported data dictionary for v1 from csv dict.csv: 3 column(s) defined" in out
    assert "NOT in the dataset: not_in_data" in out
    sidecar = lake_root / "datasets" / "orders" / "dictionary_v1.json"
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    assert record["columns"]["refund_flag"]["do_not_use"] is True
    assert record["columns"]["refund_flag"]["tests"] == ["not_null"]
    assert record["unmatched_columns"] == ["not_in_data"]

    # dict shows the user definitions BESIDE the auto facts
    assert cli.main(["dict", "orders", "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "user dictionary (imported at v1 from csv dict.csv): 3 column(s) defined" in out
    assert "post-outcome refund marker" in out and "do_not_use" in out
    assert "USER DICTIONARY" in out  # merged into the auto table's domain notes

    assert cli.main(["dict", "orders", "--json", "--root", str(lake_root)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["user_dictionary"]["source"] == "csv dict.csv"
    refund_entry = next(e for e in payload["columns"] if e["name"] == "refund_flag")
    assert refund_entry["domain_note"].startswith("USER DICTIONARY")
    assert "role do_not_use" in refund_entry["domain_note"]
    assert "excluded from baselines" in refund_entry["domain_note"]
    assert "pre-registered gates: not_null" in refund_entry["domain_note"]
    # the merged note rides the EXISTING schema: no new keys vs today's shape
    assert set(refund_entry) == {"name", "dtype", "semantic_tags", "null_ratio",
                                 "unique_count", "sample_values", "domain_note"}


def test_dict_import_flag_on_an_existing_dataset(
    orders: str, tmp_path: Path, lake_root: Path, capsys
) -> None:
    dictionary = _write_dict_csv(tmp_path)
    assert cli.main(["dict", "orders", "--import", str(dictionary), "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "user dictionary (imported at v1 from csv dict.csv)" in out


def test_dictionary_import_bad_file_is_a_fast_usage_error(
    orders_csv: Path, tmp_path: Path, lake_root: Path, capsys
) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("name,note\na,b\n", encoding="utf-8")  # no 'description' header
    assert cli.main(["ingest", "--name", "orders2", "--file", str(orders_csv),
                     "--dictionary", str(bad), "--root", str(lake_root)]) == 1
    assert "column' and 'description' headers" in capsys.readouterr().err
    assert not (lake_root / "datasets" / "orders2").exists()  # nothing half-registered


def test_dictionary_dbt_manifest_import(orders: str, tmp_path: Path, lake_root: Path, capsys) -> None:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v1.json"},
        "nodes": {
            "model.stg.orders": {
                "name": "orders", "resource_type": "model",
                "columns": {
                    "amount": {"name": "amount", "description": "funded order amount",
                               "data_tests": [{"name": "not_null"}, {"name": "unique"}]},
                    "refund_flag": {"name": "refund_flag",
                                    "description": "post-outcome refund marker",
                                    "meta": {"role": "do_not_use"}},
                },
            },
            "model.stg.other": {"name": "other", "resource_type": "model",
                                "columns": {"x": {"name": "x", "description": "unrelated"}}},
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    # dataset-name match picks the model without --model
    assert cli.main(["dict", "orders", "--import", str(path), "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "dbt manifest manifest.json:orders" in out
    assert "funded order amount" in out and "post-outcome refund marker" in out
    assert cli.main(["dict", "orders", "--json", "--root", str(lake_root)]) == 0
    payload = json.loads(capsys.readouterr().out)
    user = payload["user_dictionary"]["columns"]
    assert user["refund_flag"]["do_not_use"] is True  # role from dbt meta
    assert user["amount"]["tests"] == ["not_null", "unique"]  # dbt tests as pre-registered gates
    amount_entry = next(e for e in payload["columns"] if e["name"] == "amount")
    assert "pre-registered gates: not_null, unique" in amount_entry["domain_note"]


def test_dictionary_dbt_manifest_ambiguity_is_loud(
    orders: str, tmp_path: Path, lake_root: Path, capsys
) -> None:
    manifest = {"nodes": {
        "model.a": {"name": "alpha", "resource_type": "model",
                    "columns": {"x": {"name": "x", "description": "d"}}},
        "model.b": {"name": "beta", "resource_type": "model",
                    "columns": {"y": {"name": "y", "description": "d"}}},
    }}
    path = tmp_path / "two_models.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli.main(["dict", "orders", "--import", str(path), "--root", str(lake_root)]) == 1
    err = capsys.readouterr().err
    assert "pass --model" in err and "alpha" in err and "beta" in err
    assert cli.main(["dict", "orders", "--import", str(path), "--model", "beta",
                     "--root", str(lake_root)]) == 0
    assert "beta" in capsys.readouterr().out


def test_dictionary_yaml_subset_import(orders: str, tmp_path: Path, lake_root: Path, capsys) -> None:
    yaml_path = tmp_path / "dict.yaml"
    yaml_path.write_text(
        "columns:\n"
        "  amount:\n"
        "    description: funded order amount\n"
        "    role: feature\n"
        "  refund_flag:\n"
        "    description: post-outcome refund marker\n"
        "    do_not_use: true\n",
        encoding="utf-8",
    )
    assert cli.main(["dict", "orders", "--import", str(yaml_path), "--root", str(lake_root)]) == 0
    assert "yaml dict.yaml" in capsys.readouterr().out
    assert cli.main(["dict", "orders", "--json", "--root", str(lake_root)]) == 0
    payload = json.loads(capsys.readouterr().out)
    user = payload["user_dictionary"]["columns"]
    assert user["amount"]["description"] == "funded order amount"
    assert user["refund_flag"]["do_not_use"] is True
    # the strict reader rejects shapes it does not fully understand
    tabs = tmp_path / "tabs.yaml"
    tabs.write_text("columns:\n\tamount:\n\t\tdescription: x\n", encoding="utf-8")
    assert cli.main(["dict", "orders", "--import", str(tabs), "--root", str(lake_root)]) == 1
    assert "tabs" in capsys.readouterr().err


def test_do_not_use_column_gets_the_what_to_ignore_exclusion_with_citation(
    orders: str, tmp_path: Path, lake_root: Path, capsys
) -> None:
    """The acceptance: a do_not_use column is EXCLUDED (drop proposal) with the citation."""
    dictionary = tmp_path / "dict.csv"
    with open(dictionary, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", "description", "role", "do_not_use"])
        # int_rate is NOT a harness-flagged leak here; only the operator says no.
        writer.writerow(["channel", "the sales channel (owner forbids it)", "feature", "yes"])
    assert cli.main(["dict", "orders", "--import", str(dictionary), "--root", str(lake_root)]) == 0
    capsys.readouterr()
    assert cli.main(["prep", "suggest", "orders", "--limit", "20", "--json",
                     "--root", str(lake_root)]) == 0
    suggestions = json.loads(capsys.readouterr().out)
    drops = [s for s in suggestions if s.get("action_id") == "drop_leakage_columns"]
    assert drops, "a do_not_use column must produce a drop proposal"
    assert "channel" in drops[0]["params"]["columns"]
    assert "user dictionary v1" in drops[0]["reason"] and "do_not_use" in drops[0]["reason"]


# ---------------------------------------------------------------------------
# 3) goal — the GOAL step
# ---------------------------------------------------------------------------


GOAL_ARGS = ["--task", "classification", "--target", "churned", "--metric", "PR-AUC",
             "--objective", "catch churners before they leave",
             "--success", "recall above 0.6 at a manageable review load",
             "--fairness-column", "channel", "--do-not-use", "refund_flag",
             "--time-budget", "one afternoon"]


def test_goal_records_contract_and_deterministic_feasibility(
    orders: str, lake_root: Path, capsys
) -> None:
    assert cli.main(["goal", "orders", *GOAL_ARGS, "--json", "--root", str(lake_root)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["goal"]["task"] == "classification"
    assert record["goal"]["constraints"]["do_not_use_columns"] == ["refund_flag"]
    assert record["goal"]["constraints"]["fairness_columns"] == ["channel"]
    feasibility = record["feasibility"]
    assert any("2 classes" in line and "prevalence" in line for line in feasibility)
    assert any("leak suspects first: refund_flag" in line for line in feasibility)
    assert any("group split needed" in line and "customer_id" in line for line in feasibility)
    assert any("temporal split possible" in line for line in feasibility)
    assert any("do-not-use (excluded from baselines): refund_flag" in line for line in feasibility)
    assert any("success looks like: recall above 0.6" in line for line in feasibility)
    # deterministic + replayable: recording again yields byte-identical state
    sidecar = lake_root / "datasets" / "orders" / "goal_v1.json"
    first = sidecar.read_text(encoding="utf-8")
    assert cli.main(["goal", "orders", *GOAL_ARGS, "--root", str(lake_root)]) == 0
    capsys.readouterr()
    assert sidecar.read_text(encoding="utf-8") == first
    assert "asked_at" not in first and "recorded_at" not in first  # no timestamps: replayable


def test_goal_read_mode_and_task_inference(orders: str, lake_root: Path, capsys) -> None:
    # record with a target only: the task is INFERRED from the explored target
    assert cli.main(["goal", "orders", "--target", "churned", "--json",
                     "--root", str(lake_root)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["goal"]["task"] == "classification"  # binary target -> classification
    # no flags: re-print the recorded contract (the replay surface)
    assert cli.main(["goal", "orders", "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "recorded goal for 'orders' v1: task=classification" in out
    assert "feasibility" in out and "2 classes" in out


def test_goal_at_ingest(orders_csv: Path, lake_root: Path, capsys) -> None:
    goal = json.dumps({"task": "understand-only", "target": "churned",
                       "constraints": {"do_not_use_columns": ["refund_flag"]}})
    assert cli.main(["ingest", "--name", "fresh", "--file", str(orders_csv), "--target", "churned",
                     "--goal", goal, "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "recorded goal for v1: task=understand-only" in out
    sidecar = lake_root / "datasets" / "fresh" / "goal_v1.json"
    goal_record = json.loads(sidecar.read_text(encoding="utf-8"))
    assert goal_record["goal"]["task"] == "understand-only"
    assert "metric" not in goal_record["goal"]  # absent keys stay absent, never guessed
    # a goal citing a column the dataset lacks fails loudly (after the ingest)
    bad = json.dumps({"task": "classification", "target": "not_a_column"})
    assert cli.main(["ingest", "--name", "fresh", "--file", str(orders_csv), "--append",
                     "--goal", bad, "--root", str(lake_root)]) == 1
    err = capsys.readouterr().err
    assert "was ingested, but the goal was NOT recorded" in err and "not_a_column" in err
    assert cli.main(["goal", "ghost", "--root", str(lake_root)]) == 1


def test_goal_note_is_cited_in_suggest(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["goal", "orders", *GOAL_ARGS, "--root", str(lake_root)]) == 0
    capsys.readouterr()
    assert cli.main(["prep", "suggest", "orders", "--limit", "20", "--json",
                     "--root", str(lake_root)]) == 0
    suggestions = json.loads(capsys.readouterr().out)
    notes = [s for s in suggestions if s.get("action_id") is None and "recorded goal" in s["reason"]]
    assert notes and "PR-AUC" in notes[-1]["reason"]


# ---------------------------------------------------------------------------
# 4) rate_by — the Interrogate TABLE/JSON layer
# ---------------------------------------------------------------------------


def test_rate_by_numeric_bins_table_and_json(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["rate_by", "orders", "--by", "amount", "--target", "churned",
                     "--bins", "4", "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "target rate by 'amount'" in out and "bin/level" in out
    assert "overall target rate:" in out
    assert "column strength (grouped AUROC):" in out

    assert cli.main(["rate_by", "orders", "--by", "amount", "--bins", "4", "--json",
                     "--root", str(lake_root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["by"] == "amount" and result["target"] == "churned" and result["bins"] == 4
    assert len(result["groups"]) == 4
    assert sum(group["share"] for group in result["groups"]) == pytest.approx(1.0, abs=0.01)
    first, last = result["groups"][0], result["groups"][-1]
    assert float(first["label"].split("..")[0]) < float(last["label"].split("..")[1])
    for group in result["groups"]:
        assert {"label", "n", "share", "target_rate", "lift"} <= set(group)


def test_rate_by_leak_marker_and_categorical_levels(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["rate_by", "orders", "--by", "refund_flag", "--target", "churned",
                     "--json", "--root", str(lake_root)]) == 0
    leak = json.loads(capsys.readouterr().out)
    assert leak["leak"] is True  # refund_flag IS the target: grouped AUROC ~ 1
    assert cli.main(["rate_by", "orders", "--by", "refund_flag", "--target", "churned",
                     "--root", str(lake_root)]) == 0
    assert "<- TOO STRONG: leak?" in capsys.readouterr().out

    assert cli.main(["rate_by", "orders", "--by", "channel", "--target", "churned",
                     "--root", str(lake_root)]) == 0
    out = capsys.readouterr().out
    assert "web" in out and "app" in out and "store" in out


def test_rate_by_suppresses_small_cells(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["rate_by", "orders", "--by", "amount", "--target", "churned",
                     "--bins", "60", "--json", "--root", str(lake_root)]) == 0
    result = json.loads(capsys.readouterr().out)
    suppressed = [group for group in result["groups"] if group.get("suppressed")]
    assert suppressed and all(group["target_rate"] is None for group in suppressed)
    assert result["min_cell"] == 5
    # the human table names the suppression honestly
    assert cli.main(["rate_by", "orders", "--by", "amount", "--target", "churned",
                     "--bins", "60", "--root", str(lake_root)]) == 0
    assert "suppressed" in capsys.readouterr().out


def test_rate_by_time_drift_and_questions_log(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["rate_by", "orders", "--by", "channel", "--target", "churned",
                     "--time", "month", "--json", "--root", str(lake_root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["over_time"] and result["over_time"][0]["period"] == "2025-01"
    assert len(result["over_time"]) == 12
    questions = lake_root / "datasets" / "orders" / "questions.jsonl"
    lines = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines()]
    assert [entry["kind"] for entry in lines] == ["rate_by"] * len(lines)
    assert lines[-1]["by"] == "channel" and lines[-1]["time"] == "month"
    assert "asked_at" in lines[-1]  # the loop's memory is an audit trail


def test_rate_by_rejects_unknown_columns(orders: str, lake_root: Path, capsys) -> None:
    assert cli.main(["rate_by", "orders", "--by", "ghost_col", "--root", str(lake_root)]) == 1
    assert "ghost_col" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 5) defaults byte-identity — no dictionary/goal state, today's behavior
# ---------------------------------------------------------------------------


def test_dict_json_keys_are_unchanged_without_a_user_dictionary(
    orders: str, lake_root: Path, capsys
) -> None:
    assert cli.main(["dict", "orders", "--json", "--root", str(lake_root)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"dataset", "industry", "sub_domain", "columns", "generated_at"}
    assert all(set(entry) == {"name", "dtype", "semantic_tags", "null_ratio",
                              "unique_count", "sample_values", "domain_note"}
               for entry in payload["columns"])


def test_suggest_is_unchanged_without_dictionary_or_goal(
    orders: str, lake_root: Path, capsys
) -> None:
    assert cli.main(["prep", "suggest", "orders", "--limit", "20", "--json",
                     "--root", str(lake_root)]) == 0
    blob = capsys.readouterr().out
    assert "operator do-not-use" not in blob and "recorded goal" not in blob


def test_explore_feasibility_covers_the_r1_verdict_table(orders: str, lake_root: Path) -> None:
    """R1 §4.3: every feasibility question is answerable from the recorded verdict."""
    from studio import eda
    from studio.datalake import DataLake

    lake = DataLake(root=lake_root)
    record = lake.record_goal("orders", {"task": "classification", "target": "churned"})
    text = "\n".join(record["feasibility"])
    for fragment in (
        "binary classification feasible",           # usable target
        "supervised signal exists",                 # any signal at all
        "leak suspects first",                      # leak suspects
        "group split needed",                       # honest split (entity)
        "temporal split possible",                  # honest split (time)
        "grain sane",                               # sane grain
    ):
        assert fragment in text, fragment
    assert eda.feasibility(eda.explore(_orders_rows(), target="churned"),
                           {"task": "forecast"}) == eda.feasibility(
        eda.explore(_orders_rows(), target="churned"), {"task": "forecast"})  # pure function

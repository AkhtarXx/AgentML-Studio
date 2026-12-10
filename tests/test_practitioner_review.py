"""Regression tests for the practitioner-review findings (hidden leaks, splits, routing, SRM)."""

from __future__ import annotations

import json
import random

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from libs.harness_core.training_split import build_split_manifest, split_warnings
from services.router_service.classifier import _normalize_tokens
from studio.datalake import DataLake
from studio.prep_session import PrepSession
from studio.trainer import TrainingConfig, train_baseline


def _credit_rows(count: int = 600) -> list[dict]:
    rng = random.Random(7)
    rows = []
    for index in range(count):
        fico = rng.randint(550, 820)
        default = int(rng.random() < (820 - fico) / 400)
        rows.append({
            "customer_id": str(index),
            "fico": fico,
            "dti": round(rng.random(), 3),
            "sex": rng.choice("MF"),
            # Harmless name, perfect separation: only a value-based screen can catch it.
            "days_since_last_pmt": rng.randint(91, 200) if default else rng.randint(0, 30),
            "settled": default,  # binary copy of the label
            "default": default,
        })
    return rows


def test_auroc_screen_reports_every_leak_including_binary_copies() -> None:
    rows = _credit_rows()
    profile = profile_tabular_data("credit", rows, metadata={"target_column": "default"})
    finding = next(
        f for f in compute_sota_statistical_findings(profile, rows)
        if f.finding_id == "core_stat_target_leakage_auroc"
    )
    flagged = {rec["feature"] for rec in finding.metric_value["all_offenders"]}
    assert {"days_since_last_pmt", "settled"} <= flagged
    assert "fico" not in flagged


def test_trainer_bans_value_detected_leak_and_protected_attribute() -> None:
    rows = _credit_rows()
    manifest = build_split_manifest("credit", 1, rows, target="default", group_column="customer_id")
    for feature in ("days_since_last_pmt", "sex"):
        with pytest.raises(ValueError, match=feature):
            train_baseline(rows, manifest, TrainingConfig(task="classification", features=["fico", feature]))
    report = train_baseline(
        rows, manifest,
        TrainingConfig(task="classification", features=["fico", "days_since_last_pmt"],
                       confirmed_features=["days_since_last_pmt"]),
    )
    assert {"auc", "gini", "ks"} <= set(report["test"]["scores"])


def test_split_warnings_flag_tiny_test_partition() -> None:
    rows = [{"id": str(i), "y": i % 2} for i in range(40)]
    manifest = build_split_manifest("tiny", 1, rows, target="y", test_fraction=0.2)
    assert any("only 8 rows" in warning for warning in split_warnings(manifest))


def test_split_suggestion_groups_by_repeated_entity_not_row_id(tmp_path) -> None:
    rng = random.Random(3)
    rows = [
        {"order_id": str(i), "customer_id": str(rng.randint(1, 120)), "revenue": round(rng.random() * 90, 2),
         "converted": int(rng.random() < 0.2)}
        for i in range(800)
    ]
    lake = DataLake(tmp_path)
    lake.register_rows("orders", rows, target="converted")
    split = [s for s in PrepSession(lake).suggest("orders", limit=50) if s.get("action_id") == "split_train_test"]
    assert split and split[0]["params"]["group_column"] == "customer_id"


def test_srm_runs_on_arm_column_named_by_value_only(tmp_path) -> None:
    rows = [
        {"order_id": str(i), "grp": "control" if i % 100 < 57 else "treatment", "revenue": i % 50, "cart_value": i % 7}
        for i in range(4000)
    ]
    lake = DataLake(tmp_path)
    lake.register_rows("ab_orders", rows)
    result = lake.run_harness("ab_orders")
    srm = [g for g in result["gates"] if g["gate_id"] == "ECM-GATE-03"]
    assert srm and not srm[0]["passed"] and "grp" in srm[0]["details"]


def test_router_tokens_stem_inflections_without_mangling_short_words() -> None:
    tokens = _normalize_tokens("churned")
    assert "churn" in tokens
    assert "order" in _normalize_tokens("orders")
    assert "statu" not in _normalize_tokens("status")
    assert "clas" not in _normalize_tokens("class")


def test_ingest_target_must_exist(tmp_path) -> None:
    with pytest.raises(ValueError, match="not in the dataset"):
        DataLake(tmp_path).register_rows("x", [{"a": 1}], target="missing")


def test_large_versions_are_analysed_on_a_strided_sample(tmp_path, monkeypatch) -> None:
    import studio.datalake as datalake

    monkeypatch.setattr(datalake, "ANALYSIS_SAMPLE_ROWS", 100)
    assert len(datalake._analysis_sample(list(range(1000)), 100)) == 100
    lake = DataLake(tmp_path)
    rows = [{"id": str(i), "x": i % 13, "y": i % 2} for i in range(1000)]
    monkeypatch.setattr(datalake, "_analysis_sample", lambda r, cap=100: r[::10] if len(r) > cap else r)
    handle = lake.register_rows("big", rows)
    meta = lake.get_profile("big").metadata
    assert handle.row_count == 1000 and len(lake.get_rows("big")) == 1000
    assert meta["lake_full_row_count"] == 1000 and meta["lake_analysis_rows"] == 100


def test_databricks_http_path_survives_git_bash_rewrite() -> None:
    from studio.warehouse import DatabricksBrowser

    browser = DatabricksBrowser(hostname="x.cloud.databricks.com",
                                http_path="C:/Program Files/Git/sql/1.0/warehouses/d70e6408d4450144")
    assert browser.http_path == "/sql/1.0/warehouses/d70e6408d4450144"


def test_snowflake_token_cache_only_with_user() -> None:
    from studio.warehouse import SnowflakeBrowser

    base = {"account": "a-b", "role": "R", "compute": "WH"}
    assert "client_store_temporary_credential" not in SnowflakeBrowser(**base).options()
    assert SnowflakeBrowser(**base, user="me").options()["client_store_temporary_credential"] is True


def test_warehouse_profile_fills_missing_flags(tmp_path) -> None:
    from types import SimpleNamespace

    from studio.warehouse_catalog import _connection_job, _remember_profile

    _remember_profile("snowflake", {"account": "a-b", "role": "R", "compute": "WH", "user": "me"})
    args = SimpleNamespace(provider="snowflake", action="check", connection_env=None, account=None, role=None,
                           compute=None, user=None)
    job = _connection_job(args)
    assert job.browser_connection.options()["user"] == "me"
    args.role = "OTHER"
    assert _connection_job(args).browser_connection.role == "OTHER"  # flags still win


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="Windows Credential Manager only")
def test_chunked_credential_store_round_trips_large_tokens() -> None:
    pytest.importorskip("win32cred")
    from studio.token_store import ChunkedWinCredKeyring

    store, secret = ChunkedWinCredKeyring(), "t" * 6000 + "end"
    try:
        store.set_password("agentml-pytest", "user", secret)
        assert store.get_password("agentml-pytest", "user") == secret
    finally:
        store.delete_password("agentml-pytest", "user")
    assert store.get_password("agentml-pytest", "user") is None


def test_snowflake_pat_setup_stores_secret_without_returning_it(monkeypatch) -> None:
    from contextlib import contextmanager

    import studio.token_store as token_store
    from studio.warehouse import SnowflakeBrowser
    from studio.warehouse_catalog import WarehouseOperationError, setup_snowflake_pat

    stored = {}
    monkeypatch.setattr(token_store, "save_secret", lambda name, value: stored.__setitem__(name, value))
    monkeypatch.setattr(token_store, "load_secret", lambda name: stored.get(name))

    class FakeCatalog:
        statements: list = []

        def query(self, statement, limit=10):
            self.statements.append(statement)
            if "CURRENT_USER" in statement:
                return [{"studio_user": "ME"}]
            if statement.startswith("DESCRIBE USER"):
                return [{"property": "LOGIN_NAME", "value": "me@example.com"}]
            if "SET AUTHENTICATION POLICY" in statement:
                raise WarehouseOperationError("user already has a policy")
            return []

        @contextmanager
        def cursor(self):
            catalog = self

            class Cursor:
                description = [("token_name",), ("token_secret",)]

                def execute(self, statement):
                    catalog.statements.append(statement)

                def fetchone(self):
                    return ("AGENTML_STUDIO", "pat-secret-value")

            yield Cursor()

    catalog = FakeCatalog()
    browser = SnowflakeBrowser(account="org-acct", role="ANALYST", compute="WH")
    result = setup_snowflake_pat(catalog, browser, 30)
    assert "pat-secret-value" not in str(result)
    assert result["authentication_policy"].startswith("kept")  # existing policy never replaced
    assert any("ROLE_RESTRICTION = 'ANALYST' DAYS_TO_EXPIRY = 30" in s for s in catalog.statements)
    assert result["user"] == "me@example.com"
    options = SnowflakeBrowser(account="org-acct", role="ANALYST", compute="WH", user="me@example.com", auth="pat").options()
    assert options["authenticator"] == "PROGRAMMATIC_ACCESS_TOKEN" and options["token"] == "pat-secret-value"
    with pytest.raises(ValueError, match="pat-setup"):
        SnowflakeBrowser(account="org-acct", role="ANALYST", compute="WH", user="OTHER", auth="pat").options()


def test_sql_query_is_fast_path_and_sandboxed(tmp_path) -> None:
    pytest.importorskip("duckdb")
    lake = DataLake(tmp_path / "lake")
    lake.register_rows("sales", [{"region": "ab"[i % 2], "amount": i} for i in range(500)])
    out = lake.query("sales", "SELECT region, SUM(amount) AS total FROM data GROUP BY 1 ORDER BY 1")
    assert out["rows"] == [["a", sum(range(0, 500, 2))], ["b", sum(range(1, 500, 2))]]
    assert lake.query("sales", "SELECT * FROM data", max_rows=10)["truncated"] is True
    secret = tmp_path / "secret.txt"
    secret.write_text("token")
    for attack in (f"SELECT * FROM read_text('{secret.as_posix()}')", "COPY data TO 'x.csv'",
                   "SET enable_external_access = true", "SELECT 1; SELECT 2"):
        with pytest.raises(ValueError):
            lake.query("sales", attack)


def test_file_ingest_streams_and_reports_rows_past_the_cap(tmp_path) -> None:
    source = tmp_path / "big.csv"
    source.write_text("id,v\n" + "".join(f"{i},{i % 7}\n" for i in range(300)), encoding="utf-8")
    lake = DataLake(tmp_path / "lake")
    handle = lake.register_file("big", source, max_rows=120)
    assert handle.row_count == 120
    assert lake.get_profile("big").metadata["lake_rows_seen"] == 300
    assert len(lake.get_rows("big")) == 120


def test_agent_tools_split_then_train_and_refuse_leaks(tmp_path) -> None:
    from studio.mcp_server import StudioMCP, ToolArgumentError

    mcp = StudioMCP(root=tmp_path / "lake", ingest_root=tmp_path)
    mcp.tools.lake.register_rows("credit", _credit_rows(), target="default")
    split = mcp._tools_call({"name": "split_dataset", "arguments": {
        "name": "credit", "target": "default", "group_column": "customer_id"}})
    split = json.loads(split["content"][0]["text"])
    assert split["train_rows"] > split["test_rows"] > 0
    trained = json.loads(mcp._tools_call({"name": "train_model", "arguments": {
        "name": "credit", "manifest_id": split["manifest_id"],
        "config": {"task": "classification", "features": ["fico", "dti"]}}})["content"][0]["text"])
    assert {"auc", "brier"} <= set(trained["test"]["scores"])
    assert "predictions" not in json.dumps(trained)
    with pytest.raises(ToolArgumentError, match="days_since_last_pmt"):
        mcp._tools_call({"name": "train_model", "arguments": {
            "name": "credit", "manifest_id": split["manifest_id"],
            "config": {"task": "classification", "features": ["fico", "days_since_last_pmt"]}}})


def test_trainer_blocks_value_leaks_even_when_label_name_is_not_recognised() -> None:
    from libs.harness_core.training_split import entity_overlap_warning

    rows = [{**row, "defaulted": row.pop("default"), "flag_b": row["settled"],
             "acct_review_score": row["days_since_last_pmt"]} for row in _credit_rows()]
    for row in rows:
        row.pop("settled"), row.pop("days_since_last_pmt")
        row["customer_id"] = str(int(row["customer_id"]) % 150)  # repeat customers
    manifest = build_split_manifest("credit", 1, rows, target="defaulted", group_column="customer_id")
    for leak in ("flag_b", "acct_review_score"):
        with pytest.raises(ValueError, match=leak):
            train_baseline(rows, manifest, TrainingConfig(task="classification", features=["fico", leak]))
    assert entity_overlap_warning(rows, "credit", None) and not entity_overlap_warning(rows, "credit", "customer_id")


def _adversarial_rows(seed: int = 11, n: int = 3000) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        y = int(rng.random() < 0.3)
        rows.append({
            "store": str(rng.randint(1, 400)),
            "basket": round(rng.lognormvariate(3, 0.6), 2),
            # categorical whose levels map to the label
            "zone": rng.choice(["n1", "n2", "n3"]) if y else rng.choice(["s1", "s2", "s3", "s4"]),
            # non-monotone: label lives in the middle of the range
            "score_x": rng.uniform(40, 60) if y else rng.choice([rng.uniform(0, 35), rng.uniform(65, 100)]),
            "items": rng.randint(1, 9),
            "y_out": y,
        })
    return rows


def test_grouped_screen_catches_categorical_and_non_monotone_leaks_with_neutral_names(tmp_path) -> None:
    rows = _adversarial_rows()
    lake = DataLake(tmp_path)
    lake.register_rows("plain", rows, target="y_out")
    finding = next(f for f in lake.run_harness("plain")["findings"]
                   if f["finding_id"] == "core_stat_target_leakage_auroc")
    assert {"zone", "score_x"} <= set(finding["affected_columns"])
    assert not {"basket", "items", "store"} & set(finding["affected_columns"])
    manifest = build_split_manifest("plain", 1, rows, target="y_out")
    for leak in ("zone", "score_x"):
        with pytest.raises(ValueError, match=leak):
            train_baseline(rows, manifest, TrainingConfig(task="classification", features=["basket", leak]))
    report = train_baseline(rows, manifest, TrainingConfig(task="classification", features=["basket", "items"]))
    assert report["test"]["scores"]["auc"] < 0.7  # clean features: no hidden leak left


def test_srm_finds_arm_column_with_product_named_treatment(tmp_path) -> None:
    rows = [{"order_id": str(i), "lp_bucket": "control" if i % 100 < 53 else "new_checkout",
             "revenue": i % 50, "cart_value": i % 7} for i in range(6000)]
    lake = DataLake(tmp_path)
    lake.register_rows("ab", rows)
    srm = [g for g in lake.run_harness("ab")["gates"] if g["gate_id"] == "ECM-GATE-03"]
    assert srm and not srm[0]["passed"] and "lp_bucket" in srm[0]["details"]

"""Round 7 P0.4 — quarantine_pii hash hardening: HMAC-SHA256 with an
operator-held secret (docs/research/round7/IMPLEMENTATION_PLAN.md P0.4,
L14 F21).

Proves the security properties the weak salt-in-lineage design lacked:

  * method="hash" is HMAC-SHA256 keyed by an OPERATOR-HELD secret resolved
    out-of-band: explicit executor argument (operator API/CLI only) ->
    env AGENTML_PII_KEY -> per-lake key file <root>/.pii_key
    (auto-generated 32-byte hex on first use, operator-settable);
  * digests are HMAC-verified (recomputation matches) and differ across keys;
  * a model-supplied salt/secret in params is REJECTED with a clear error at
    both the action and the executor (model-settable secret = the force-flag
    anti-pattern, L14 F9/F21), and a model-supplied copy of the private
    secret channel is ignored — the operator key is the one that hashes;
  * the secret NEVER reaches lineage params, the emitted code file, the
    ActionResult the model sees, or ANY file in the lake besides the key
    file itself: records carry method "hmac-sha256" + a key REFERENCE only;
  * method="mask" is unchanged and needs no key.

All offline: tmp_path lakes, monkeypatched env, small rows, no network.
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
from pathlib import Path

import pytest

from studio.actions import registry
from studio.actions.domain import (
    PII_KEY_ENV,
    PII_KEY_FILENAME,
    PII_SECRET_PARAM,
)
from studio.datalake import DataLake
from studio.executor import PreprocessExecutor
from studio.prep_session import PrepSession

ROWS: list[dict] = [
    {"ssn": "123-45-6789", "phone": "555-0100", "readmitted": 1},
    {"ssn": "987-65-4321", "phone": "555-0101", "readmitted": 0},
    {"ssn": None, "phone": None, "readmitted": 1},
]


def _hmac(secret: str, value) -> str:
    """Reference implementation the emitted docs promise: hmac-sha256(key, value)."""
    return hmac.new(
        secret.encode("utf-8"), str(value).encode("utf-8"), hashlib.sha256
    ).hexdigest()


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


@pytest.fixture()
def patients(lake: DataLake) -> str:
    lake.register_rows("patients", [dict(row) for row in ROWS])
    return "patients"


@pytest.fixture()
def executor(lake: DataLake) -> PreprocessExecutor:
    """Unguarded executor (guard=None): P0.4 is orthogonal to B1/B2/B3."""
    return PreprocessExecutor(lake)


def _lake_files_except_key_file(lake: DataLake) -> list[Path]:
    key_file = (lake.root / PII_KEY_FILENAME).resolve()
    return [
        path
        for path in lake.root.rglob("*")
        if path.is_file() and path.resolve() != key_file
    ]


# ---------------------------------------------------------------------------
# 1. hashing is HMAC-SHA256, verified by recomputation
# ---------------------------------------------------------------------------


class TestHmacHashing:
    def test_hash_is_hmac_verified_and_stable(self, monkeypatch):
        monkeypatch.setenv(PII_KEY_ENV, "operator-key-1")
        _, apply_fn, _ = registry.get_action("quarantine_pii")
        out1 = apply_fn(ROWS, {"columns": ["ssn", "phone"], "method": "hash"})
        out2 = apply_fn(ROWS, {"columns": ["ssn", "phone"], "method": "hash"})
        assert out1 == out2                                   # stable
        assert out1[0]["ssn"] == _hmac("operator-key-1", "123-45-6789")
        assert out1[0]["phone"] == _hmac("operator-key-1", "555-0100")
        assert out1[1]["ssn"] == _hmac("operator-key-1", "987-65-4321")
        assert out1[2]["ssn"] is None and out1[2]["phone"] is None  # None passes through
        assert out1[0]["readmitted"] == 1                        # non-targets untouched
        assert len(out1[0]["ssn"]) == 64                        # sha256 hex

    def test_hash_differs_across_keys(self, monkeypatch):
        _, apply_fn, _ = registry.get_action("quarantine_pii")
        monkeypatch.setenv(PII_KEY_ENV, "operator-key-1")
        first = apply_fn(ROWS, {"columns": ["ssn"], "method": "hash"})
        monkeypatch.setenv(PII_KEY_ENV, "operator-key-2")
        second = apply_fn(ROWS, {"columns": ["ssn"], "method": "hash"})
        assert first[0]["ssn"] != second[0]["ssn"]              # keyed: differs per key
        assert second[0]["ssn"] == _hmac("operator-key-2", "123-45-6789")

    def test_hash_without_any_secret_is_refused(self, monkeypatch):
        """No unkeyed fallback, no random key: a bare digest of a low-entropy
        identifier is brute-forceable pseudonymisation (L14 F21)."""
        monkeypatch.delenv(PII_KEY_ENV, raising=False)
        _, apply_fn, _ = registry.get_action("quarantine_pii")
        with pytest.raises(ValueError, match="operator-held secret"):
            apply_fn(ROWS, {"columns": ["ssn"], "method": "hash"})

    def test_mask_is_unchanged_and_needs_no_key(self, monkeypatch):
        monkeypatch.delenv(PII_KEY_ENV, raising=False)
        _, apply_fn, _ = registry.get_action("quarantine_pii")
        rows = [{"ssn": "123789"}, {"ssn": "ab"}, {"ssn": 123456789}, {"ssn": None}]
        out = apply_fn(rows, {"columns": ["ssn"], "method": "mask"})
        assert [row["ssn"] for row in out] == ["***789", "**", "******789", None]


# ---------------------------------------------------------------------------
# 2. model-supplied secrets are rejected; the private channel is inert
# ---------------------------------------------------------------------------


class TestModelSecretsRejected:
    @pytest.mark.parametrize("bad_key", ["salt", "secret"])
    def test_action_rejects_salt_or_secret_params(self, monkeypatch, bad_key):
        monkeypatch.setenv(PII_KEY_ENV, "operator-key-1")
        _, apply_fn, _ = registry.get_action("quarantine_pii")
        with pytest.raises(ValueError, match="not accepted"):
            apply_fn(ROWS, {"columns": ["ssn"], "method": "hash", bad_key: "attacker"})
        with pytest.raises(ValueError, match="not accepted"):
            apply_fn(ROWS, {"columns": ["ssn"], "method": "mask", bad_key: "attacker"})

    @pytest.mark.parametrize("bad_key", ["salt", "secret"])
    def test_executor_rejects_salt_or_secret_params(
        self, lake: DataLake, monkeypatch, bad_key
    ):
        """The rejection fires in the executor funnel (the only path MCP has)
        BEFORE any secret resolution or key-file generation side effects."""
        monkeypatch.delenv(PII_KEY_ENV, raising=False)
        executor = PreprocessExecutor(lake)
        with pytest.raises(ValueError, match="not accepted"):
            executor.apply(
                "patients",
                "quarantine_pii",
                {"columns": ["ssn"], "method": "hash", bad_key: "attacker"},
            )
        assert not (lake.root / PII_KEY_FILENAME).exists()   # no side effects

    def test_model_supplied_private_channel_value_is_ignored(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        """A model-supplied _pii_secret must never become the HMAC key: the
        executor drops it and resolves the operator-held secret instead."""
        monkeypatch.setenv(PII_KEY_ENV, "operator-key-1")
        result = executor.apply(
            patients,
            "quarantine_pii",
            {"columns": ["ssn"], "method": "hash", PII_SECRET_PARAM: "attacker-key"},
        )
        stored = lake.get_rows(patients)
        assert stored[0]["ssn"] == _hmac("operator-key-1", "123-45-6789")
        assert stored[0]["ssn"] != _hmac("attacker-key", "123-45-6789")
        # and the attacker value is not echoed back through the result
        assert "attacker-key" not in json.dumps(result.model_dump())


# ---------------------------------------------------------------------------
# 3. secret resolution order: explicit -> env -> lake key file
# ---------------------------------------------------------------------------


class TestSecretResolutionOrder:
    def test_explicit_operator_argument_wins_over_env(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        monkeypatch.setenv(PII_KEY_ENV, "env-key")
        result = executor.apply(
            patients,
            "quarantine_pii",
            {"columns": ["ssn"], "method": "hash"},
            pii_secret="cli-key",
        )
        assert result.params["method"] == "hmac-sha256"
        assert result.params["key"] == "explicit"
        assert lake.get_rows(patients)[0]["ssn"] == _hmac("cli-key", "123-45-6789")

    def test_env_beats_lake_key_file(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        (lake.root / PII_KEY_FILENAME).write_text("file-key\n", encoding="utf-8")
        monkeypatch.setenv(PII_KEY_ENV, "env-key")
        result = executor.apply(
            patients, "quarantine_pii", {"columns": ["ssn"], "method": "hash"}
        )
        assert result.params["key"] == f"env:{PII_KEY_ENV}"
        assert lake.get_rows(patients)[0]["ssn"] == _hmac("env-key", "123-45-6789")

    def test_lake_key_file_autogenerated_32_byte_hex_on_first_use(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        monkeypatch.delenv(PII_KEY_ENV, raising=False)
        key_file = lake.root / PII_KEY_FILENAME
        assert not key_file.exists()
        result = executor.apply(
            patients, "quarantine_pii", {"columns": ["ssn"], "method": "hash"}
        )
        assert key_file.is_file()
        secret = key_file.read_text(encoding="utf-8").strip()
        assert len(secret) == 64                       # 32 bytes serialized as hex
        int(secret, 16)                                # valid hex
        assert result.params["key"] == f"lake-file:{PII_KEY_FILENAME}"
        assert lake.get_rows(patients)[0]["ssn"] == _hmac(secret, "123-45-6789")

    def test_lake_key_file_is_reused_not_regenerated(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        monkeypatch.delenv(PII_KEY_ENV, raising=False)
        first = executor.apply(
            patients, "quarantine_pii", {"columns": ["ssn"], "method": "hash"}
        )
        secret = (lake.root / PII_KEY_FILENAME).read_text(encoding="utf-8").strip()
        digest_v2 = lake.get_rows(patients)[0]["ssn"]

        second = executor.apply(
            patients, "quarantine_pii", {"columns": ["phone"], "method": "hash"}
        )
        assert (
            lake.root / PII_KEY_FILENAME
        ).read_text(encoding="utf-8").strip() == secret      # same key file
        assert lake.get_rows(patients)[0]["phone"] == _hmac(secret, "555-0100")
        assert second.params["key"] == first.params["key"]
        assert digest_v2  # sanity: the first apply really hashed


# ---------------------------------------------------------------------------
# 4. the secret never leaks to lineage / emitted code / results / lake files
# ---------------------------------------------------------------------------


class TestSecretNeverRecorded:
    def test_env_secret_absent_from_every_lake_artifact(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        secret = "TOP-SECRET-operator-key-do-not-log"
        monkeypatch.setenv(PII_KEY_ENV, secret)
        result = executor.apply(
            patients, "quarantine_pii", {"columns": ["ssn", "phone"], "method": "hash"}
        )
        assert result.blocked is False

        # lineage JSONL: method + key REFERENCE only
        lineage_path = lake.root / "datasets" / patients / "lineage.jsonl"
        assert lineage_path.is_file()
        raw_lineage = lineage_path.read_text(encoding="utf-8")
        assert secret not in raw_lineage
        record = json.loads(raw_lineage.strip())
        assert record["params"] == {
            "columns": ["ssn", "phone"],
            "method": "hmac-sha256",
            "key": f"env:{PII_KEY_ENV}",
        }
        # the parsed pydantic entry agrees
        assert lake.get_lineage(patients)[0].params["key"] == f"env:{PII_KEY_ENV}"

        # emitted pandas code: hmac-sha256 + reference, no secret, valid python
        code_text = lake.code_path(result.lineage_id).read_text(encoding="utf-8")
        assert "hmac-sha256" in code_text
        assert f"key reference: env:{PII_KEY_ENV}" in code_text
        assert secret not in code_text
        assert "hmac.new(key" in code_text
        ast.parse(code_text)

        # ActionResult the model sees: redacted params, no secret anywhere
        assert result.params["method"] == "hmac-sha256"
        assert secret not in json.dumps(result.model_dump())

        # grep-test across the whole lake (lineage JSONL, code, sqlite, CSVs):
        # the secret appears in NO file (there is no .pii_key in this tier)
        for path in _lake_files_except_key_file(lake):
            assert secret.encode() not in path.read_bytes(), str(path)

    def test_lake_file_secret_absent_from_lineage_and_code(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        monkeypatch.delenv(PII_KEY_ENV, raising=False)
        result = executor.apply(
            patients, "quarantine_pii", {"columns": ["ssn"], "method": "hash"}
        )
        secret = (lake.root / PII_KEY_FILENAME).read_text(encoding="utf-8").strip()

        # the key file is the ONLY file in the lake that holds the secret
        for path in _lake_files_except_key_file(lake):
            assert secret.encode() not in path.read_bytes(), str(path)

        record = json.loads(
            (lake.root / "datasets" / patients / "lineage.jsonl")
            .read_text(encoding="utf-8")
            .strip()
        )
        assert record["params"]["key"] == f"lake-file:{PII_KEY_FILENAME}"
        code_text = lake.code_path(result.lineage_id).read_text(encoding="utf-8")
        assert secret not in code_text
        assert f"open({PII_KEY_FILENAME!r}" in code_text       # references the file
        assert "os.environ" not in code_text

    def test_explicit_secret_absent_from_lineage_and_code(
        self, lake: DataLake, patients: str, executor: PreprocessExecutor, monkeypatch
    ):
        monkeypatch.delenv(PII_KEY_ENV, raising=False)
        secret = "explicit-op-secret-XYZ"
        result = executor.apply(
            patients,
            "quarantine_pii",
            {"columns": ["ssn"], "method": "hash"},
            pii_secret=secret,
        )
        assert secret not in json.dumps(result.model_dump())
        for path in _lake_files_except_key_file(lake):
            assert secret.encode() not in path.read_bytes(), str(path)
        code_text = lake.code_path(result.lineage_id).read_text(encoding="utf-8")
        assert "key reference: explicit" in code_text

    def test_guarded_session_redacts_the_same_way(
        self, lake: DataLake, patients: str, monkeypatch
    ):
        """The PrepSession funnel (what MCP apply_action drives) redacts too:
        even a BLOCKED apply's lineage/blocked_reason cannot carry the secret,
        because the guard only ever sees the redacted record params."""
        secret = "session-secret-42"
        monkeypatch.setenv(PII_KEY_ENV, secret)
        session = PrepSession(lake)
        result = session.apply(
            patients, "quarantine_pii", {"columns": ["ssn"], "method": "hash"}
        )
        assert secret not in json.dumps(result.model_dump())
        assert secret not in (result.blocked_reason or "")
        raw_lineage = (lake.root / "datasets" / patients / "lineage.jsonl").read_text(
            encoding="utf-8"
        )
        assert secret not in raw_lineage
        assert result.params["key"] == f"env:{PII_KEY_ENV}"


# ---------------------------------------------------------------------------
# 5. emitted code: records the method + key reference, never the secret
# ---------------------------------------------------------------------------


class TestEmittedCode:
    @pytest.fixture()
    def code_fn(self):
        return registry.get_action("quarantine_pii")[2]

    def test_env_reference_snippet(self, code_fn):
        code = code_fn(
            {"columns": ["ssn"], "method": "hash", "key": f"env:{PII_KEY_ENV}"},
            {"dataset": "patients", "columns": ["ssn"]},
        )
        assert "hmac-sha256" in code
        assert f"key reference: env:{PII_KEY_ENV}" in code
        assert f"os.environ[{PII_KEY_ENV!r}]" in code
        assert "hmac.new(key" in code
        ast.parse(code)

    def test_lake_file_reference_snippet(self, code_fn):
        code = code_fn(
            {"columns": ["ssn"], "method": "hash", "key": f"lake-file:{PII_KEY_FILENAME}"},
            {"dataset": "patients", "columns": ["ssn"]},
        )
        assert f"key reference: lake-file:{PII_KEY_FILENAME}" in code
        assert f"open({PII_KEY_FILENAME!r}" in code
        assert "os.environ" not in code
        ast.parse(code)

    def test_explicit_reference_snippet_points_at_env(self, code_fn):
        code = code_fn(
            {"columns": ["ssn"], "method": "hash", "key": "explicit"},
            {"dataset": "patients", "columns": ["ssn"]},
        )
        assert "key reference: explicit" in code
        assert f"os.environ[{PII_KEY_ENV!r}]" in code   # operator re-exports it
        ast.parse(code)

    def test_no_reference_defaults_to_env_and_stays_secret_free(self, code_fn):
        code = code_fn({"columns": ["ssn"], "method": "hash"}, {})
        assert f"key reference: env:{PII_KEY_ENV}" in code
        assert "salt" not in code.lower()
        ast.parse(code)

    def test_mask_snippet_unchanged(self, code_fn):
        code = code_fn({"columns": ["ssn"], "method": "mask"}, {})
        assert "_mask" in code
        assert "hmac" not in code
        ast.parse(code)

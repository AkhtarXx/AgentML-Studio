"""Fix Wave 7 — OPERATOR batch tests (agent: fix7-operator implementer).

The P3-followup warning this batch answers (P3_followup_de.md): "Six fix
waves went to the measured-by-their-own-campaign path ... and exactly one
fix to the operator path. Meanwhile the two cheapest operator seams — the
file→v2 CLI flag and a drift exit code — survived all six waves untouched."
Plus the campaign's biggest measured scale wall (KC12_criteo_45M.md): the
run-card byproduct materialized every stored row as Python dicts to hash the
version — py-spy-pinned ``build_run_card → get_rows`` (~3.9 KB/row, ~178 GB
extrapolated at 45.8M rows) — which made ingest "impossible" past ~2M rows
even though every other phase streamed flat.

The three fixes, with their acceptance pins:

1. **Streaming run-card hash** — ``lineage.StreamingContentHash`` feeds the
   sha256 the canonical payload in byte order identical to one-shot
   ``content_hash`` (which is now implemented on top of it — the two forms
   cannot diverge), and the card consumes the stored CSV in bounded chunks
   via ``DataLake._iter_version_row_chunks`` (the streaming ``get_rows``).
   (a) hash equality: a 100k-row dataset — one-shot reference formula vs
   streamed card hash → identical; (b) memory: a fresh child process
   building the card of a 1M-row version peaks < 200 MB RSS (measured on
   this machine: ~51 MB; the pre-fix full read-back peaked ~GBs at this
   size — KC12's 1M ingest rung measured 3,934 MB); (c) the card bytes are
   unchanged — pinned against the sidecars the save writes, and the wave-0
   suite keeps its own byte-identity pins green.
2. **``--append`` CLI flag** (P3 §3 "the killer gap"; P5 §7 "the flagship
   demo flow ... not reachable from the CLI with two monthly files"):
   ``ingest file_b.csv --append`` lands as vN+1 of the existing dataset —
   auto-drift receipt vN→vN+1, eval-claims re-verified, run card emitted,
   lineage chain intact — never a reset; ``--replace`` keeps its pinned
   full-reset behavior; unknown datasets and ``--append --replace`` fail
   loudly with teaching messages.
3. **Drift exit code** (P3: "_cmd_drift still returns 0 unconditionally —
   receipt blockers don't gate"): ``studio drift`` exits 1 on FAILED
   blocker-severity checks, 0 on clean or warning-only comparisons, and the
   report is always written before the code is decided.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from studio import lineage, run_card
from studio.cli import main as cli_main
from studio.datalake import DataLake

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reference_content_hash(rows: list[dict] | None, columns: list[str] | None) -> str:
    """The PRE-wave-7 one-shot content_hash, verbatim — the byte-oracle.

    Kept as an independent reimplementation in the test so the streamed
    production path is compared against the original formula, not against
    itself (the production ``content_hash`` is now streaming-backed, which
    is exactly what these tests lock to the historical bytes).
    """
    payload = {
        "columns": [str(column) for column in (columns or [])],
        "rows": [
            {str(key): value for key, value in row.items()}
            if isinstance(row, dict)
            else row
            for row in (rows or [])
        ],
    }
    return hashlib.sha256(lineage.canonical_json(payload).encode("utf-8")).hexdigest()


def _flawed_rows() -> list[dict]:
    """12 banking-flavored rows (the wave-0 fixture shape)."""
    return [
        {
            "customer_id": f"CUST-{i:03d}",
            "loan_amnt": 5000 + 250 * i,
            "int_rate": 5.1 + 0.7 * i,
            "credit_score": "?" if i % 4 == 3 else 600 + 10 * i,
            "recovery_amount": 1200.50 if i % 3 == 0 else 0.0,
            "default": 1 if i % 3 == 0 else 0,
        }
        for i in range(12)
    ]


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


# ---------------------------------------------------------------------------
# Fix 1 — streaming run-card hash
# ---------------------------------------------------------------------------


def test_streaming_content_hash_matches_the_one_shot_formula() -> None:
    """The incremental hasher is byte-identical to the historical one-shot
    formula across the canonicalization's edge cases — at ANY chunking
    (chunk boundaries must not leak into the bytes), including empty rows,
    a None row list, non-dict rows and non-str keys."""
    edge_rows: list[dict] = [
        {"a": 1, "b": None},
        {"a": "", "b": True},
        {"a": 2.5, "b": float("nan")},
        {"a": float("inf"), "b": -0.0},
        {"a": "café ☃", "b": {"nested": [1, {"z": "x"}]}},
        {"a": 3, "b": 3.0},
        {5: "int-key", "a": 0, True: "bool-key"},
        ["passthrough", 1],
        "scalar row",
    ]
    cases: list[tuple[list | None, list[str] | None]] = [
        (None, None),
        ([], ["a"]),
        ([], None),
        (edge_rows, ["a", "b"]),
        (edge_rows, None),
        (edge_rows[:1], ["a", "b", "extra"]),
    ]
    for rows, columns in cases:
        expected = _reference_content_hash(rows, columns)
        assert lineage.content_hash(rows, columns) == expected  # the one-shot, streaming-backed
        for chunk_rows in (1, 2, 3, 7, len(edge_rows) + 5):
            hasher = lineage.StreamingContentHash(columns)
            for start in range(0, len(rows or []), chunk_rows):
                hasher.update_rows((rows or [])[start : start + chunk_rows])
            assert hasher.hexdigest() == expected, (chunk_rows, rows, columns)
            assert hasher.hexdigest() == hasher.hexdigest()  # idempotent close


def _write_csv_fixture(path: Path, row_count: int) -> None:
    """Deterministic row fixture via the lake's own streamed writer."""
    def rows():
        for i in range(row_count):
            yield {
                "order_id": f"ORD-{i:08d}",
                "amount": i / 4,
                "qty": i % 97,
                "region": ("eu", "us", "ap")[i % 3],
            }

    DataLake._write_csv(path, rows(), ["order_id", "amount", "qty", "region"])


def test_run_card_streamed_hash_equals_full_read_hash_on_100k_rows(tmp_path: Path) -> None:
    """Acceptance (a): a 100k-row dataset — the pre-fix full-read hash vs the
    streamed card hash are IDENTICAL, at every chunk size the lake iterator
    can be asked for; the card is registry-counted and byte-stable, and
    matches the sidecar the save wrote."""
    csv_path = tmp_path / "orders.csv"
    _write_csv_fixture(csv_path, 100_000)
    lake = DataLake(root=tmp_path / "lake")
    lake.register_file("orders", str(csv_path))
    assert lake.latest_version("orders") == 1

    # the OLD method, verbatim: full typed read-back + the one-shot formula
    rows = lake.get_rows("orders", 1)
    expected = _reference_content_hash(rows, list(rows[0]))

    card = run_card.build_run_card(lake, "orders", 1)
    assert card["content_hash"] == expected
    assert card["row_count"] == 100_000 and card["column_count"] == 4  # registry-sourced

    # chunk boundaries never leak into the bytes: the lake iterator at
    # several chunk sizes re-hashes to the same value
    for chunk_rows in (1, 999, 10_000, 500_000):
        hasher = lineage.StreamingContentHash(None)
        first = True
        for chunk in lake._iter_version_row_chunks("orders", 1, chunk_rows=chunk_rows):
            if first:
                hasher = lineage.StreamingContentHash(list(chunk[0]))
                first = False
            hasher.update_rows(chunk)
        assert hasher.hexdigest() == expected, chunk_rows

    # determinism: a second build is identical, and both match the sidecar
    # the save wrote (the card bytes are unchanged by the fix)
    assert run_card.build_run_card(lake, "orders", 1) == card
    sidecar = json.loads(
        (lake._dataset_dir("orders") / "runcard_v1.json").read_text(encoding="utf-8")
    )
    assert sidecar == card


def test_run_card_streamed_hash_for_direct_and_executor_versions(lake: DataLake) -> None:
    """Both version flavors hash identically: DIRECT saves (no producing
    lineage entry — columns fall back to the version's first row) and
    EXECUTOR-produced versions (columns from the producing entry's
    columns_after), including a card built for an OLDER version (the
    strided-sample profile path of the streamed reader)."""
    from studio.prep_session import PrepSession

    lake.register_rows("flawed", _flawed_rows())  # v1: direct (ingest snapshot)
    PrepSession(lake).apply(  # v2: executor-produced (the producing entry)
        "flawed", "sentinel_to_null", {"sentinals": ["?"], "columns": ["credit_score"]}
    )
    lake.save_version("flawed", _flawed_rows())  # v3: direct again
    assert lake.latest_version("flawed") == 3

    for version in (1, 2, 3):
        rows = lake.get_rows("flawed", version)
        card = run_card.build_run_card(lake, "flawed", version)
        assert card["content_hash"] == _reference_content_hash(
            rows, list(rows[0])
        ), f"v{version}"
        sidecar = json.loads(
            (lake._dataset_dir("flawed") / f"runcard_v{version}.json").read_text(encoding="utf-8")
        )
        assert sidecar == card, f"v{version} sidecar drift"
    # the executor-produced card really took the producing-entry column path
    assert run_card.build_run_card(lake, "flawed", 2)["drift_vs_previous"] is not None
    assert "no lineage entry that produced it" in " ".join(
        run_card.build_run_card(lake, "flawed", 3)["notes"]
    )


#: The measurement child: builds the run card of a stored version in a FRESH
#: process and reports its own lifetime peak RSS (the OS-tracked peak working
#: set on Windows, ru_maxrss on POSIX — "peak RSS", not a traced subset). A
#: fresh process is what isolates the operation's memory from the test
#: process's own history (the ingest setup materializes the receipt PK pass,
#: which would poison any in-process lifetime peak).
_MEASURE_CHILD = '''
import json
import sys

sys.path.insert(0, sys.argv[1])


def peak_rss_bytes():
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]
        query.restype = ctypes.c_int
        if not query(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise SystemExit("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) * (1 if sys.platform == "darwin" else 1024)


from studio.datalake import DataLake
from studio import run_card

lake = DataLake(root=sys.argv[2])
card = run_card.build_run_card(lake, sys.argv[3], 1)
print(
    json.dumps(
        {
            "content_hash": card["content_hash"],
            "row_count": card["row_count"],
            "peak_rss_bytes": peak_rss_bytes(),
        }
    )
)
'''


def test_run_card_memory_stays_flat_on_1m_rows(tmp_path: Path) -> None:
    """Acceptance (b): peak RSS during the run-card build of a 1M-row version
    stays under 200 MB (KC12's ladder measured the 1M INGEST — dominated by
    the run card's full read-back — at 3,934 MB; the card alone materialized
    ~1M dicts, and extrapolation to 45.8M rows was the 178 GB wall). The
    streamed card must be flat: one 10k-row chunk at a time. Measured on the
    dev machine: ~51 MB (interpreter + imports + one chunk). The slowest
    test in the suite (~2-3 min: 1M-row ingest at ~10k rows/s of CSV I/O
    plus the harness on its 50k sample, then the measured rebuild) — that
    cost buys the acceptance number on real data, not a scaled-down proxy.
    """
    csv_path = tmp_path / "criteo_shape.csv"
    _write_csv_fixture(csv_path, 1_000_000)
    lake = DataLake(root=tmp_path / "lake")
    lake.register_file("criteo_shape", str(csv_path))
    sidecar = json.loads(
        (lake._dataset_dir("criteo_shape") / "runcard_v1.json").read_text(encoding="utf-8")
    )

    child = tmp_path / "measure_child.py"
    child.write_text(_MEASURE_CHILD, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(child), str(REPO_ROOT), str(lake.root), "criteo_shape"],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])

    assert report["row_count"] == 1_000_000  # registry-sourced, never re-loaded
    assert report["content_hash"] == sidecar["content_hash"]  # same bytes as the save's own card
    peak_mb = report["peak_rss_bytes"] / 1e6
    assert peak_mb < 200, f"peak RSS during run-card was {peak_mb:.0f} MB (budget: 200 MB)"


# ---------------------------------------------------------------------------
# Fix 2 — the --append CLI flag
# ---------------------------------------------------------------------------


def _write_close_csv(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(
            [",".join(rows[0])]
            + [",".join(str(row[column]) for column in rows[0]) for row in rows]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


_MAY = [
    {"voucher": "V-001", "vendor": "Acme", "amount": 100, "evidence": "cleared"},
    {"voucher": "V-002", "vendor": "Globex", "amount": 200, "evidence": "cleared"},
    {"voucher": "V-003", "vendor": "Acme", "amount": 300, "evidence": "pending"},
]
_JUNE = [  # vendor renamed (missing+new schema findings) and the amounts moved
    {"voucher": "V-004", "vendor": "Acme", "amount": 400, "evidence": "cleared"},
    {"voucher": "V-005", "vendor": "Globex", "amount": 500, "evidence": "cleared"},
    {"voucher": "V-006", "vendor": "Initech", "amount": 600, "evidence": "pending"},
]


def test_cli_append_lands_next_version_with_receipt_claims_and_chain(tmp_path: Path, capsys) -> None:
    """The P5 flagship, end to end from the CLI with two monthly files:
    ingest May → v1, vet a claim, ingest June with --append → v2 (NOT a
    reset) — auto-drift receipt v1→v2, eval-claims re-verified with the
    data-change flip, run card emitted, lineage chain intact, explain
    walks the chain. Then --append again (v3), and --replace keeps its
    pinned full-reset behavior."""
    lake_root = tmp_path / "lake"
    may = _write_close_csv(tmp_path / "close_may.csv", _MAY)

    assert cli_main(["ingest", "--name", "close", "--file", str(may), "--root", str(lake_root)]) == 0
    capsys.readouterr()
    assert DataLake(root=lake_root).latest_version("close") == 1

    # the operator vets May's number on v1 (the P3/P5 monthly pattern)
    assert cli_main(
        ["eval-claims", "close", "--add", '{"metric": "mean:amount", "expected_value": 200}',
         "--root", str(lake_root)]
    ) == 0
    assert "[VERIFIED] mean:amount = 200" in capsys.readouterr().out

    june = _write_close_csv(tmp_path / "close_june.csv", _JUNE)
    assert cli_main(
        ["ingest", "--name", "close", "--file", str(june), "--append", "--root", str(lake_root)]
    ) == 0
    out = capsys.readouterr().out
    assert "appended version 2" in out  # the operator surface says what happened

    lake = DataLake(root=lake_root)
    assert lake.latest_version("close") == 2  # a NEXT VERSION, not a reset
    assert (lake._dataset_dir("close") / "data_v1.csv").is_file()  # May survived
    assert (lake._dataset_dir("close") / "data_v2.csv").is_file()

    # the save-time byproducts all fired on the v1→v2 chain
    receipt = lake.save_receipt("close", 2)
    assert receipt["drift"]["mode"] == "auto"
    findings = {finding["kind"]: finding for finding in receipt["drift"]["findings"]}
    assert findings["reference_quantile_cdf"]["columns"] == ["amount"]  # the number moved
    assert all(f["severity"] in {"warning", "info"} for f in receipt["drift"]["findings"])
    assert receipt["version_diff"]["reference_version"] == 1
    (flip,) = receipt["eval_claims"]["flips"]  # June's mean:amount (500) ≠ May's (200)
    assert flip["from"] == "verified" and flip["to"] == "rejected"
    assert "claim invalidated by data change" in flip["message"]
    card2 = json.loads((lake._dataset_dir("close") / "runcard_v2.json").read_text(encoding="utf-8"))
    assert card2["version"] == 2

    # the lineage chain is intact (not wiped) and explain walks v1→v2
    assert lake.get_lineage("close") == []  # direct saves record no producing entries
    assert cli_main(["explain", "close", "--from", "1", "--to", "2", "--root", str(lake_root)]) == 0
    assert "# Explain - close v1 -> v2" in capsys.readouterr().out

    # the chain keeps growing: --append is the monthly verb
    assert cli_main(
        ["ingest", "--name", "close", "--file", str(june), "--append", "--root", str(lake_root)]
    ) == 0
    capsys.readouterr()
    assert DataLake(root=lake_root).latest_version("close") == 3
    assert DataLake(root=lake_root)._available_versions("close") == [1, 2, 3]

    # --replace keeps its pinned full-reset behavior (P3: it wipes versions,
    # lineage and claims — documented, unchanged)
    assert cli_main(
        ["ingest", "--name", "close", "--file", str(may), "--replace", "--root", str(lake_root)]
    ) == 0
    capsys.readouterr()
    lake = DataLake(root=lake_root)
    assert lake.latest_version("close") == 1
    assert lake._available_versions("close") == [1]
    assert not (lake._dataset_dir("close") / "data_v2.csv").exists()


def test_cli_append_guards_and_rows_json_path(tmp_path: Path, capsys) -> None:
    """The seam's guardrails: --append on an unregistered name is a loud,
    teaching error (not a silent new dataset); --append --replace is refused
    at the parser AND the lake; the rows-json source and the register_rows
    API honor --append too; an explicit --target survives the append."""
    lake_root = tmp_path / "lake"
    may = _write_close_csv(tmp_path / "close_may.csv", _MAY)
    assert cli_main(["ingest", "--name", "close", "--file", str(may), "--target", "amount",
                     "--root", str(lake_root)]) == 0
    capsys.readouterr()

    # unknown dataset: fail loud, teach the flag's contract
    assert cli_main(["ingest", "--name", "ghost", "--file", str(may), "--append",
                     "--root", str(lake_root)]) == 1
    assert "--append adds the NEXT version of an EXISTING dataset" in capsys.readouterr().err

    # the two version modes are mutually exclusive (parser + lake API)
    assert cli_main(["ingest", "--name", "close", "--file", str(may), "--append", "--replace",
                     "--root", str(lake_root)]) == 1
    assert "not allowed with argument --append" in capsys.readouterr().err
    lake = DataLake(root=lake_root)
    with pytest.raises(ValueError, match="mutually exclusive"):
        lake.register_rows("close", _JUNE, replace=True, append=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        lake.register_file("close", str(may), replace=True, append=True)

    # rows-json through the CLI flag
    rows_path = tmp_path / "june.json"
    rows_path.write_text(json.dumps(_JUNE), encoding="utf-8")
    assert cli_main(["ingest", "--name", "close", "--rows-json", str(rows_path), "--append",
                     "--root", str(lake_root)]) == 0
    capsys.readouterr()
    lake = DataLake(root=lake_root)
    assert lake.latest_version("close") == 2
    assert lake._version_row_counts("close", 2) == (3, 4)

    # the June delivery kept May's pinned label (save_version's carried-target
    # contract; no --target passed on the append)
    metadata = lake.get_profile("close").metadata or {}
    assert metadata.get("resolved_target") == "amount" or metadata.get("target_column") == "amount"

    # the register_rows Python API honors append as well (v3)
    assert lake.register_rows("close", _MAY, append=True).latest_version == 3
    assert DataLake(root=lake_root)._available_versions("close") == [1, 2, 3]


# ---------------------------------------------------------------------------
# Fix 3 — the drift exit code
# ---------------------------------------------------------------------------


def _drift(lake_root: Path, name: str, reference: int, candidate: int, out: Path) -> int:
    return cli_main(["drift", name, "--reference-version", str(reference),
                    "--version", str(candidate), "--output", str(out), "--root", str(lake_root)])


def test_cli_drift_exit_zero_on_clean_and_warning_only(tmp_path: Path, capsys) -> None:
    """A clean comparison exits 0, and so does a WARNING-only one (the
    anti-alert-fatigue contract: missingness/distribution/fan-out/PK
    findings are advisory and never gate), while the report still records
    the failed warning checks."""
    lake_root = tmp_path / "lake"
    rows_v1 = [{"id": str(i), "note": f"n{i}", "amount": i} for i in range(10)]
    rows_v2 = [  # same schema/types, note 40% empty -> missingness delta 0.4 > 0.15
        {"id": str(i), "note": "" if i % 5 in (1, 2, 3, 4) else f"n{i}", "amount": i}
        for i in range(10)
    ]
    lake = DataLake(root=lake_root)
    lake.register_rows("drifts", rows_v1)
    lake.save_version("drifts", rows_v2)

    clean_out = tmp_path / "clean.json"
    assert _drift(lake_root, "drifts", 1, 1, clean_out) == 0  # v1 vs itself: clean
    checks = json.loads(clean_out.read_text(encoding="utf-8"))["checks"]
    assert all(check["passed"] for check in checks)
    capsys.readouterr()

    warn_out = tmp_path / "warn.json"
    assert _drift(lake_root, "drifts", 1, 2, warn_out) == 0  # warnings never gate
    report = json.loads(warn_out.read_text(encoding="utf-8"))
    failed = [check for check in report["checks"] if not check["passed"]]
    assert failed, "the warning-only fixture must actually fail a check"
    assert all(check["severity"] == "warning" for check in failed)
    assert any(check["details"] == "missingness" for check in failed)


def test_cli_drift_exit_one_on_blocker_findings(tmp_path: Path, capsys) -> None:
    """A FAILED blocker-severity check (type change here; missing column and
    role/unit conflicts are the same tier) exits 1 — receipt blockers now
    gate — and the full report is still written first (evidence before the
    verdict), with `check`'s own data-problem exit code untouched."""
    lake_root = tmp_path / "lake"
    rows_v1 = [{"id": str(i), "amount": i} for i in range(10)]
    rows_v2 = [{"id": str(i), "amount": "high" if i % 2 else "low"} for i in range(10)]
    rows_v3 = [{"id": str(i), "amount": i, "extra": "x"} for i in range(10)]
    lake = DataLake(root=lake_root)
    lake.register_rows("drifts", rows_v1)
    lake.save_version("drifts", rows_v2)  # numeric -> text: blocker tier
    lake.save_version("drifts", rows_v3)  # type restored + a new (info-tier) column

    blocker_out = tmp_path / "blocker.json"
    assert _drift(lake_root, "drifts", 1, 2, blocker_out) == 1  # THE fix: blockers gate
    report = json.loads(blocker_out.read_text(encoding="utf-8"))
    blockers = [
        check for check in report["checks"]
        if not check["passed"] and check["severity"] == "blocker"
    ]
    assert blockers and blockers[0]["details"] == "type"
    assert blockers[0]["affected_columns"] == ["amount"]
    capsys.readouterr()

    info_out = tmp_path / "info.json"
    assert _drift(lake_root, "drifts", 1, 3, info_out) == 0  # info-tier new column: no gate
    report = json.loads(info_out.read_text(encoding="utf-8"))
    assert any(
        check["details"] == "new_column" and not check["passed"]
        for check in report["checks"]
    )

    # a dropped required column is the other blocker shape: still exit 1
    drop_out = tmp_path / "drop.json"
    lake.register_rows("dropped", rows_v1, replace=True)
    lake.save_version("dropped", [{"id": str(i)} for i in range(10)])
    assert _drift(lake_root, "dropped", 1, 2, drop_out) == 1
    report = json.loads(drop_out.read_text(encoding="utf-8"))
    assert any(
        check["details"] == "missing_column" and check["severity"] == "blocker"
        for check in report["checks"]
    )

# KC17 — Box-Plots for Education (DrivenData comp #4, registry NK-5, pick #2)
# The multi-output text-tabular ladder: naive -> base -> mtext -> blend -> xgb
# -> combined -> rf-probe -> verify. Idempotent: every phase skips completed
# work, so a dead session resumes on the next one from the state file.
#
# Anchors (LAW 0, verified 2026-12-15):
#   Winner quocnle public 0.3665 / private 0.3650 — "My model is based on
#   Online Learning, specifically a Logistic Regression model that uses the
#   hashing trick..." (host winners repo table, fetched).
#   Metric: multi_multi_log_loss — the host's own implementation, verbatim
#   below (drivendataorg/metrics/metrics.py / box-plots-sklearn/src/models).
#   Data: community mirror byte-exact vs the host benchmark notebook's sizes
#   (all three files) and label counts (17/17 spot checks EXACT).
import csv
import glob
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import traceback
import zipfile

STATE = "/content/kc17_state.jsonl"
WORK = "/content/agentml"
LAKE = f"{WORK}/datalake_colab"
DATA = "/content/data"
RUNS = "/content/runs"
T0 = time.time()

PINNED_SHA = "dbdb4acf50c3d1dcf2debebd91ccd664fbe00fde"
REPO = "https://github.com/AkhtarXx/AgentML-Studio.git"

ZIP_URL = "https://raw.githubusercontent.com/guptajianshul/reboot/master/DataSet.zip"
ZIP_BYTES = 20103236
# Uncompressed sizes: byte-exact match to the host's own benchmark notebook
# ls output (drivendata/boxplots-for-education-benchmark, data/provided/).
FILES = {
    "TrainingData.csv": {"bytes": 125429589, "md5": "0ddc27d9ed0b5999767931d9b3bd68b5", "rows": 400277},
    "TestData.csv": {"bytes": 8141126, "md5": "b1cb450b1b4208edcfe9464ca63e0c27", "rows": 50064},
    "SubmissionFormat.csv": {"bytes": 75186775, "md5": "950f059cc25086dbf70959db8d3dccdf", "rows": 50064},
}
# Host-notebook label counts (spot-check parity anchors)
HOST_COUNTS = {
    "Function": {"Teacher Compensation": 86354, "Substitute Compensation": 62215, "NO_LABEL": 59579,
                 "Aides Compensation": 19858, "Instructional Materials & Supplies": 19711,
                 "Facilities & Maintenance": 19617, "Professional Development": 19102,
                 "Student Transportation": 14371, "Food Services": 14203},
    "Use": {"Instruction": 203608, "NO_LABEL": 78712, "O&M": 45868, "ISPD": 26118,
            "Pupil Services & Enrichment": 23779, "Leadership": 15715, "Business Services": 6120,
            "Untracked Budget Set-Aside": 357},
}
# Submission-format canonical order (the 104 Column__Label columns)
CATEGORIES = ["Function", "Object_Type", "Operating_Status", "Position_Type", "Pre_K",
              "Reporting", "Sharing", "Student_Type", "Use"]
GROUP_BOUNDARIES = [37, 48, 51, 76, 79, 82, 87, 96, 104]
FEATURES = ["FTE", "Facility_or_Department", "Function_Description", "Fund_Description",
            "Job_Title_Description", "Location_Description", "Object_Description",
            "Position_Extra", "Program_Description", "SubFund_Description",
            "Sub_Object_Description", "Text_1", "Text_2", "Text_3", "Text_4", "Total"]
WINNER_PUBLIC, WINNER_PRIVATE = 0.3665, 0.3650

BASE_CONFIG = {"task": "classification", "features": FEATURES, "selection_metric": "logloss",
               "budget_seconds": 3600}
RUNGS = [
    ("naive", {}),
    ("base", {"boosting": True}),
    ("blend", {"boosting": True, "ensemble_blend": True}),
    ("xgb", {"boosting": True, "boosting_xgb": True}),
    ("combined", {"boosting": True, "boosting_xgb": True, "ensemble_blend": True}),
]
TEXT_FEATURES = ["Facility_or_Department", "Function_Description", "Fund_Description",
                 "Job_Title_Description", "Location_Description", "Object_Description",
                 "Position_Extra", "Program_Description", "SubFund_Description",
                 "Sub_Object_Description", "Text_1", "Text_2", "Text_3", "Text_4"]


def log(event, **kw):
    rec = {"event": event, "t": round(time.time() - T0, 1), **kw}
    with open(STATE, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def run(cmd, timeout=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"subprocess timeout after {timeout}s"


def cli(*args):
    return (f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} "
            f"python -m studio.cli {' '.join(args)}")


def done_marker(name):
    return os.path.exists(f"{RUNS}/.._{name}_.done")


def mark_done(name):
    open(f"{RUNS}/.._{name}_.done", "w").write("ok\n")


# ---------------------------------------------------------------- phase 0: env
def phase_env():
    if done_marker("env"):
        return
    if not glob.glob(f"{WORK}/.git"):
        code, out = run(f"git clone -q {REPO} {WORK}", timeout=1800)
        log("clone", code=code, tail=out[-200:] if code else "")
    code, out = run(f"git -C {WORK} fetch -q origin 2>/dev/null; "
                    f"git -C {WORK} reset -q --hard {PINNED_SHA} && git -C {WORK} clean -qfd")
    head = run(f"git -C {WORK} rev-parse HEAD")[1].strip()
    log("pinned_commit", sha=head)
    code, out = run(f"cd {WORK} && (uv pip install -q --system -e '.[large-tabular,scale,boosting-xgb]' "
                    f"2>&1 || pip install -q -e '.[large-tabular,scale,boosting-xgb]' 2>&1) | tail -2",
                    timeout=3600)
    vers = run(f"cd {WORK} && python -c \"import lightgbm, sklearn, xgboost; "
               f"print(lightgbm.__version__, sklearn.__version__, xgboost.__version__)\"")
    mem = run("free -g | sed -n 2p")[1].split()
    log("install_done", code=code, versions=vers[1].strip()[:80],
        cpu=os.cpu_count(), mem_total_gb=mem[1] if len(mem) > 1 else None)
    mark_done("env")


# --------------------------------------------------------------- phase 1: data
def phase_data():
    if done_marker("data"):
        return
    os.makedirs(DATA, exist_ok=True)
    zip_path = f"{DATA}/DataSet.zip"
    if not (os.path.exists(zip_path) and os.path.getsize(zip_path) == ZIP_BYTES):
        for attempt in range(5):
            code, out = run(f"curl -sL --retry 5 --retry-delay 2 -C - -m 900 -o {zip_path} '{ZIP_URL}'",
                            timeout=1000)
            if os.path.exists(zip_path) and os.path.getsize(zip_path) == ZIP_BYTES:
                break
            log("zip_download_retry", attempt=attempt,
                size=os.path.getsize(zip_path) if os.path.exists(zip_path) else 0)
            time.sleep(15)
    assert os.path.exists(zip_path) and os.path.getsize(zip_path) == ZIP_BYTES, "zip size mismatch"
    z = zipfile.ZipFile(zip_path)
    provenance = {}
    for name, spec in FILES.items():
        raw = z.read(name)
        digest = hashlib.md5(raw).hexdigest()
        assert len(raw) == spec["bytes"], (name, len(raw), spec["bytes"])
        assert digest == spec["md5"], (name, digest)
        # Header rewrite: the raw CSV's first column has an empty name (the
        # host's own notebook reads it as index_col=0); name it 'id'.
        text = raw.decode("utf-8")
        first_nl = text.index("\n")
        body = text[first_nl + 1:]
        out_name = name.replace(".csv", "_id.csv")
        with open(f"{DATA}/{out_name}", "w", encoding="utf-8", newline="") as fh:
            fh.write("id," + text[:first_nl].lstrip(",") + "\n")
            fh.write(body)
        rows = body.count("\n")
        assert rows == spec["rows"], (name, rows, spec["rows"])
        provenance[name] = {"bytes": len(raw), "md5": digest, "rows": rows,
                            "zip_crc": hex(z.getinfo(name).CRC)}
    # label-count parity vs the host notebook
    counts = {col: {} for col in HOST_COUNTS}
    with open(f"{DATA}/TrainingData_id.csv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            for col in HOST_COUNTS:
                key = row[col]
                counts[col][key] = counts[col].get(key, 0) + 1
    for col, expect in HOST_COUNTS.items():
        for label, n in expect.items():
            assert counts[col].get(label) == n, (col, label, counts[col].get(label), n)
    log("data_verified", provenance=provenance, label_parity="EXACT")
    # canonical submission columns
    with open(f"{DATA}/SubmissionFormat_id.csv", encoding="utf-8", newline="") as fh:
        cols = next(csv.reader(fh))
    sub_cols = cols[1:]
    assert len(sub_cols) == 104
    groups = {}
    for c in sub_cols:
        groups.setdefault(c.split("__", 1)[0], []).append(c)
    assert list(groups) == CATEGORIES, list(groups)
    sizes = [len(groups[c]) for c in CATEGORIES]
    assert sizes == [b - a for a, b in zip([0] + GROUP_BOUNDARIES[:-1], GROUP_BOUNDARIES)], sizes
    with open(f"{DATA}/canonical_columns.json", "w") as fh:
        json.dump(sub_cols, fh)
    log("submission_columns_verified", columns=104, group_sizes=sizes)
    mark_done("data")


# ----------------------------------------------------- phase 2: ingest + harness
def phase_ingest():
    if done_marker("ingest"):
        return
    code, out = run(cli("ingest --name boxplots --file " + DATA + "/TrainingData_id.csv --target Function"),
                    timeout=7200)
    log("ingest_done", code=code, tail=out[-300:] if code else "")
    assert code == 0, out[-500:]
    code, out = run(cli("harness boxplots --json --refresh"), timeout=10800)
    with open(f"{RUNS}/kc17_harness.json", "w") as fh:
        fh.write(out)
    try:
        summary = json.loads(out)
        log("harness_done", industry=summary.get("industry"),
            sub_domain=summary.get("sub_domain"), confidence=summary.get("confidence"),
            gates_failed=len(summary.get("gate_failures", [])), findings=len(summary.get("findings", [])))
    except Exception:
        log("harness_done", parse="failed", tail=out[-300:])
    mark_done("ingest")


# ---------------------------------------------------------- phase 3: the splits
def phase_splits():
    if done_marker("splits"):
        return
    for cat in CATEGORIES:
        man = f"{DATA}/boxplots_{cat}_manifest.json"
        if not os.path.exists(man):
            code, out = run(cli(f"prep split boxplots --target {cat} --test-fraction 0.2 "
                                f"--seed 0 --output {man}"), timeout=7200)
            log("split_done", target=cat, code=code, tail=out[-200:] if code else "")
            assert code == 0, out[-500:]
    partitions = {}
    for cat in CATEGORIES:
        with open(f"{DATA}/boxplots_{cat}_manifest.json") as fh:
            man = json.load(fh)
        partitions[cat] = (man["train_indices"], man["test_indices"])
    first = partitions[CATEGORIES[0]]
    for cat in CATEGORIES[1:]:
        assert partitions[cat] == first, f"partition drift on {cat}"
    log("splits_verified", identical_partitions=True, train=len(first[0]), test=len(first[1]))
    mark_done("splits")


# ------------------------------------------------- phase 4: tabular ladder rungs
def train_one(rung, cat, cfg, hard_timeout=4 * 3600):
    run_json = f"{RUNS}/{rung}_{cat}.json"
    if os.path.exists(run_json):
        try:
            with open(run_json) as fh:
                json.load(fh)
            return "skipped"
        except Exception:
            os.remove(run_json)
    cfg_path = f"{RUNS}/config_{rung}_{cat}.json"
    with open(cfg_path, "w") as fh:
        json.dump(cfg, fh)
    man = f"{DATA}/boxplots_{cat}_manifest.json"
    started = time.time()
    code, out = run(cli(f"train boxplots --manifest {man} --config {cfg_path} --output {run_json}"),
                    timeout=hard_timeout)
    rec = {"event": "train_done", "rung": rung, "target": cat, "code": code,
           "wall_s": round(time.time() - started, 1)}
    if code == 0 and os.path.isfile(run_json):
        try:
            with open(run_json) as fh:
                rj = json.load(fh)
            rec["selected"] = rj.get("selected")
            test_scores = (rj.get("test") or {}).get("scores") or {}
            rec["test_logloss"] = test_scores.get("logloss")
            rec["test_accuracy"] = test_scores.get("accuracy")
            rec["consultations"] = rj.get("test_consultations")
            rec["warnings"] = [str(w)[:150] for w in (rj.get("warnings") or [])[:3]]
            refit = rj.get("refit")
            rec["refit"] = refit.get("mode") if isinstance(refit, dict) else None
        except Exception:
            rec["tail"] = out[-300:]
    else:
        rec["tail"] = out[-400:]
    log(**rec)
    return "ran" if code == 0 else "failed"


# ------------------------------------------ phase 5: sealed assembly + scoring
def sealed_scorer():
    """multi_multi_log_loss — verbatim from DrivenData's own metrics.py."""

    def multi_multi_log_loss(predicted, actual, class_column_indices, eps=1e-15):
        import numpy as np
        class_scores = np.ones(len(class_column_indices), dtype=np.float64)
        for k, this_class_indices in enumerate(class_column_indices):
            preds_k = predicted[:, this_class_indices].astype(np.float64)
            preds_k /= np.clip(preds_k.sum(axis=1).reshape(-1, 1), eps, np.inf)
            actual_k = actual[:, this_class_indices]
            y_hats = np.clip(preds_k, eps, 1 - eps)
            sum_logs = np.sum(actual_k * np.log(y_hats))
            class_scores[k] = (-1.0 / actual.shape[0]) * sum_logs
        return np.average(class_scores), class_scores

    return multi_multi_log_loss


def load_holdout():
    """Actuals for the sealed partition, in manifest test-index order.

    Manifest indices are positions in the ingested snapshot (= CSV data-row
    order), NOT id values — ids are scattered ints.
    """
    import numpy as np
    with open(f"{DATA}/boxplots_{CATEGORIES[0]}_manifest.json") as fh:
        man = json.load(fh)
    test_idx = man["test_indices"]
    keep = set(test_idx)
    rows = {}
    with open(f"{DATA}/TrainingData_id.csv", encoding="utf-8", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            if i in keep:
                rows[i] = row
    with open(f"{DATA}/canonical_columns.json") as fh:
        sub_cols = json.load(fh)
    col_index = {c: j for j, c in enumerate(sub_cols)}
    n = len(test_idx)
    actual = np.zeros((n, 104), dtype=np.float64)
    ids = np.empty(n, dtype=np.int64)
    for position, index in enumerate(test_idx):
        row = rows[index]
        ids[position] = int(row["id"])
        for cat in CATEGORIES:
            actual[position, col_index[f"{cat}__{row[cat]}"]] = 1.0
    assert actual.sum(axis=1).sum() == 9 * n, "one label per category per row"
    return sub_cols, ids, actual, man


def assemble_tabular(rung, sub_cols, actual):
    import numpy as np
    col_index = {c: j for j, c in enumerate(sub_cols)}
    matrix = np.zeros_like(actual)
    per_run = {}
    for cat in CATEGORIES:
        with open(f"{RUNS}/{rung}_{cat}.json") as fh:
            rj = json.load(fh)
        classes = rj["classes"]
        preds = np.asarray(rj["test"]["predictions"], dtype=np.float64)
        assert preds.shape[0] == actual.shape[0], (preds.shape, actual.shape)
        for col in sub_cols:
            c, label = col.split("__", 1)
            if c != cat:
                continue
            assert label in classes, f"{rung}/{cat}: label {label!r} missing from classes"
            matrix[:, col_index[col]] = preds[:, classes.index(label)]
        per_run[cat] = {"selected": rj.get("selected"),
                        "test_logloss": (rj.get("test") or {}).get("scores", {}).get("logloss"),
                        "consultations": rj.get("test_consultations")}
    return matrix, per_run


def score_rung(rung, matrix, actual, extra=None):
    scorer = sealed_scorer()
    starts = [0] + GROUP_BOUNDARIES[:-1]
    indices = [list(range(a, b)) for a, b in zip(starts, GROUP_BOUNDARIES)]
    sealed, per_class = scorer(matrix, actual, indices)
    out = {"rung": rung, "sealed_multi_multi_log_loss": float(sealed),
           "per_category": {CATEGORIES[i]: float(per_class[i]) for i in range(9)},
           **(extra or {})}
    with open(f"{RUNS}/kc17_rung_{rung}_sealed.json", "w") as fh:
        json.dump(out, fh, indent=1)
    log("rung_sealed", **out)
    return sealed


def phase_tabular_rungs(sub_cols, actual):
    for rung, extra in RUNGS:
        if os.path.exists(f"{RUNS}/kc17_rung_{rung}_sealed.json"):
            continue
        statuses = [train_one(rung, cat, {**BASE_CONFIG, **extra}) for cat in CATEGORIES]
        if any(s == "failed" for s in statuses):
            log("rung_aborted", rung=rung, statuses=statuses)
            continue
        matrix, per_run = assemble_tabular(rung, sub_cols, actual)
        score_rung(rung, matrix, actual, {"per_run": per_run})


# ------------------------------------------------------- phase 6: the mtext rung
def phase_mtext(sub_cols, ids, actual):
    sealed_path = f"{RUNS}/kc17_rung_mtext_sealed.json"
    if os.path.exists(sealed_path):
        return
    run_json = f"{RUNS}/mtext_run.json"
    if not os.path.exists(run_json):
        import pandas as pd
        with open(f"{DATA}/boxplots_{CATEGORIES[0]}_manifest.json") as fh:
            man = json.load(fh)
        train_idx = set(man["train_indices"])
        df = pd.read_csv(f"{DATA}/TrainingData_id.csv", low_memory=False)  # positional index
        text = df[TEXT_FEATURES].fillna("").agg(" ".join, axis=1)
        wide = pd.DataFrame(0, index=df.index, columns=sub_cols, dtype="int8")
        for cat in CATEGORIES:
            for col in [c for c in sub_cols if c.split("__", 1)[0] == cat]:
                wide[col] = (df[cat] == col.split("__", 1)[1]).astype("int8").values
        positions = list(df.index)
        train_rows = [i for i in positions if i in train_idx]
        hold_rows = list(man["test_indices"])
        assert len(train_rows) + len(hold_rows) == len(df)
        train_df = wide.loc[train_rows].copy()
        train_df.insert(0, "text", text.iloc[train_rows].values)
        train_df.insert(0, "id", df["id"].astype(str).iloc[train_rows].values)
        hold_df = pd.DataFrame({"id": df["id"].astype(str).iloc[hold_rows].values,
                                "text": text.iloc[hold_rows].values})
        train_df.to_csv(f"{DATA}/mtext_train.csv", index=False)
        hold_df.to_csv(f"{DATA}/mtext_holdout.csv", index=False)
        log("mtext_data_built", train=len(train_df), holdout=len(hold_df),
            positives_per_label_min=int(wide.loc[train_rows].sum().min()))
        argv = ["python", "-m", "studio.cli", "text-multilabel-train",
                "--train", f"{DATA}/mtext_train.csv", "--predict", f"{DATA}/mtext_holdout.csv",
                "--text-column", "text", "--id", "id", "--labels", *sub_cols,
                "--hash-features", "131072",
                "--output", run_json]
        env = dict(os.environ)
        env["AGENTANALYSE_LAKE_ROOT"] = LAKE
        started = time.time()
        try:
            p = subprocess.run(argv, cwd=WORK, env=env, capture_output=True, text=True,
                              timeout=5 * 3600)
            code, out = p.returncode, (p.stdout or "") + (p.stderr or "")
        except subprocess.TimeoutExpired:
            code, out = 124, "subprocess timeout"
        log("mtext_done", code=code, wall_s=round(time.time() - started, 1),
            tail=out[-400:] if code else "")
        assert code == 0, out[-500:]
    import numpy as np
    with open(run_json) as fh:
        rj = json.load(fh)
    preds = np.asarray(rj["probabilities"], dtype=np.float64)
    assert preds.shape == actual.shape, (preds.shape, actual.shape)
    assert [int(x) for x in rj["prediction_ids"]] == [int(x) for x in ids.tolist()]
    score_rung("mtext", preds, actual, {"selected": rj.get("selected"),
                                        "validation_macro_auc": rj.get("validation_macro_auc"),
                                        "note": "tool text-multilabel path: hashing trick + SGD log-loss"})


# ------------------------------------------------------- phase 7: rf probe arm
def phase_rf(sub_cols, actual):
    sealed_path = f"{RUNS}/kc17_rung_rf_sealed.json"
    capped_path = f"{RUNS}/kc17_rf_budget_capped.json"
    if os.path.exists(sealed_path) or os.path.exists(capped_path):
        return
    cfg = {**BASE_CONFIG, "boosting": True, "random_forest": True}
    # Worst-case probe first: Function is the widest target (37 classes).
    status = train_one("rf", "Function", cfg, hard_timeout=3 * 3600)
    probe = f"{RUNS}/rf_Function.json"
    if status == "failed" or not os.path.exists(probe):
        json.dump({"rung": "rf", "status": "probe_failed", "probe_target": "Function"},
                  open(capped_path, "w"), indent=1)
        log("rf_probe_failed")
        return
    with open(probe) as fh:
        rj = json.load(fh)
    rf_status = [c for c in (rj.get("validation") or []) if c.get("candidate") == "random_forest"]
    if rf_status and rf_status[0].get("status") not in ("completed",):
        json.dump({"rung": "rf", "status": "budget_capped", "probe_target": "Function",
                   "rf_candidate_status": rf_status[0].get("status"),
                   "selected": rj.get("selected")},
                  open(capped_path, "w"), indent=1)
        log("rf_budget_capped", probe="Function", status=rf_status[0].get("status"))
        return
    for cat in CATEGORIES[1:]:
        if train_one("rf", cat, cfg, hard_timeout=3 * 3600) == "failed":
            log("rung_aborted", rung="rf", target=cat)
            return
    matrix, per_run = assemble_tabular("rf", sub_cols, actual)
    score_rung("rf", matrix, actual, {"per_run": per_run})


# ------------------------------------------------------------ phase 8: verify
def phase_verify():
    if done_marker("verify"):
        return
    sealed = {}
    for rung, _ in RUNGS:
        path = f"{RUNS}/kc17_rung_{rung}_sealed.json"
        if os.path.exists(path):
            with open(path) as fh:
                sealed[rung] = json.load(fh)["sealed_multi_multi_log_loss"]
    for extra in ("mtext", "rf"):
        path = f"{RUNS}/kc17_rung_{extra}_sealed.json"
        if os.path.exists(path):
            with open(path) as fh:
                sealed[extra] = json.load(fh)["sealed_multi_multi_log_loss"]
    tabular = {k: v for k, v in sealed.items() if k != "mtext"}
    if not tabular:
        log("verify_skipped", reason="no tabular rungs")
        return
    primary = min(tabular, key=tabular.get)
    log("primary_selected", rung=primary, sealed=sealed)
    for cat in CATEGORIES:
        out_path = f"{RUNS}/verify_{primary}_{cat}.json"
        if os.path.exists(out_path):
            continue
        code, out = run(cli(f"train boxplots --manifest {DATA}/boxplots_{cat}_manifest.json "
                            f"--verify-run {RUNS}/{primary}_{cat}.json --output {out_path}"),
                        timeout=4 * 3600)
        status = None
        if os.path.exists(out_path):
            with open(out_path) as fh:
                status = json.load(fh).get("status")
        log("verify_done", rung=primary, target=cat, code=code, status=status)
    mark_done("verify")


# ------------------------------------------------------- phase 9: ledger + final
def phase_final():
    path = f"{RUNS}/kc17_final_report.json"
    if os.path.exists(path):
        return
    ledger = {}
    db_path = os.path.expanduser("~/.agentml/holdout_ledger.sqlite")
    if os.path.exists(db_path):
        db = sqlite3.connect(db_path)
        try:
            for mh, reason, count in db.execute(
                    "SELECT manifest_hash, reason, COUNT(*) FROM holdout_consultations "
                    "GROUP BY manifest_hash, reason").fetchall():
                ledger.setdefault(mh, {})[reason] = count
        finally:
            db.close()
    ladder = {}
    for rung in [r[0] for r in RUNGS] + ["mtext", "rf"]:
        p = f"{RUNS}/kc17_rung_{rung}_sealed.json"
        if os.path.exists(p):
            with open(p) as fh:
                ladder[rung] = json.load(fh)
    naive = ladder.get("naive", {}).get("sealed_multi_multi_log_loss")
    for rung, block in ladder.items():
        s = block["sealed_multi_multi_log_loss"]
        block["depth_vs_quocnle_public"] = ((naive - s) / (naive - WINNER_PUBLIC)) if naive else None
    routing = {}
    try:
        with open(f"{RUNS}/kc17_harness.json") as fh:
            harness = json.load(fh)
        routing = {k: harness.get(k) for k in ("industry", "sub_domain", "confidence")}
        routing["gate_failures"] = len(harness.get("gate_failures", []))
        routing["findings"] = len(harness.get("findings", []))
    except Exception:
        routing = {"note": "harness json unreadable"}
    report = {
        "competition": "DrivenData #4 Box-Plots for Education (registry NK-5)",
        "winner_anchor": {"user": "quocnle", "public": WINNER_PUBLIC, "private": WINNER_PRIVATE},
        "naive_holdout": naive, "ladder": ladder,
        "holdout_ledger": ledger, "routing": routing, "pinned_commit": PINNED_SHA,
    }
    capped = f"{RUNS}/kc17_rf_budget_capped.json"
    if os.path.exists(capped):
        with open(capped) as fh:
            report["rf_arm"] = json.load(fh)
    with open(path, "w") as fh:
        json.dump(report, fh, indent=1)
    log("final_report_written", path=path, naive=naive,
        best={k: v["sealed_multi_multi_log_loss"] for k, v in ladder.items()})
    with open(STATE, "a") as fh:
        fh.write(json.dumps({"event": "KC17_DONE", "t": round(time.time() - T0, 1)}) + "\n")
    print("===KC17_DONE===", flush=True)


def main():
    os.makedirs(RUNS, exist_ok=True)
    for name, fn in (("env", phase_env), ("data", phase_data), ("ingest", phase_ingest),
                     ("splits", phase_splits)):
        fn()
    sub_cols, ids, actual, _ = load_holdout()
    log("holdout_loaded", rows=actual.shape[0])
    for name, fn in (("tabular_rungs", lambda: phase_tabular_rungs(sub_cols, actual)),
                     ("mtext", lambda: phase_mtext(sub_cols, ids, actual)),
                     ("rf", lambda: phase_rf(sub_cols, actual)),
                     ("verify", phase_verify), ("final", phase_final)):
        try:
            fn()
        except Exception:
            log(f"phase_error", phase=name, error=traceback.format_exc()[-1500:])
            raise


if __name__ == "__main__":
    main()

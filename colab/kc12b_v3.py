# KC12b v3 — the full-version is IN THE LAKE (45,840,617 committed before the
# save-receipt PK pass OOMed — the SECOND wall, pinned at datalake.py:1508:
# pk_duplicate_findings(get_profile, get_snapshot_rows) full-materializes).
# This pass: (1) DuckDB verify on the full version (KC12 parity: 11,745,438
# clicks, CTR 0.25622), (2) trainer rungs on the CLEAN train.tsv with the
# FIXED config (v2's rungs never ran).
import glob
import json
import os
import subprocess
import time

STATE = "/content/ladder_v3_state.jsonl"
WORK = "/content/agentml"
LAKE = f"{WORK}/datalake_colab"
T0 = time.time()

FEATURES = [f"I{i}" for i in range(1, 14)] + [f"C{i}" for i in range(1, 27)]
CONFIG = {
    "task": "classification",
    "features": FEATURES,
    "boosting": True,
    "selection_metric": "auc",
    "budget_seconds": 3600,
}


def log(event, **kw):
    rec = {"event": event, "t": round(time.time() - T0, 1), **kw}
    with open(STATE, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def run(cmd, timeout=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


# ---------------- PHASE 1: the full version queryable? (KC12 parity) ----------------
log("save_receipt_state", exists=os.path.exists(
    f"{LAKE}/datasets/criteo_full/save_receipt_v1.json"))
t = time.time()
code, out = run(
    f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli sql criteo_full "
    f"\"SELECT count(*) AS rows, sum(label) AS clicks FROM data\" 2>&1 | tail -5",
    timeout=3600,
)
log("full_sql_verify", code=code, wall_s=round(time.time() - t, 1), out=out.strip()[-300:])

# ---------------- PHASE 2: trainer rungs (clean TSV, fixed config) ----------------
for rung in (1_000_000, 2_000_000, 5_000_000):
    name = f"crt{rung // 1000}k"
    cfg = f"/content/{name}_config.json"
    with open(cfg, "w") as fh:
        json.dump(CONFIG, fh)
    if not glob.glob(f"{LAKE}/datasets/{name}/*.csv"):
        t = time.time()
        code, out = run(
            f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli ingest "
            f"--name {name} --file /content/train.tsv --target label --max-rows {rung}",
            timeout=2 * 3600,
        )
        log("ingest_rung_done", rung=rung, code=code, wall_s=round(time.time() - t, 1),
            tail=(out[-300:] if code else ""))
        if code:
            continue
    else:
        log("ingest_rung_reused", rung=rung)
    man = f"/content/{name}_manifest.json"
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli prep split {name} "
        f"--target label --output {man}",
        timeout=2 * 3600,
    )
    log("split_done", rung=rung, code=code)
    if code:
        continue
    run_json = f"/content/{name}_run.json"
    log("train_rung_begin", rung=rung)
    t = time.time()
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli train {name} "
        f"--manifest {man} --config {cfg} --output {run_json}",
        timeout=5 * 3600,
    )
    wall = round(time.time() - t, 1)
    rec = {"event": "train_rung_done", "rung": rung, "code": code, "wall_s": wall}
    if code == 0 and os.path.isfile(run_json):
        with open(run_json) as fh:
            rj = json.load(fh)
        rec["selected"] = rj.get("selected")
        rec["sealed"] = {k: rj.get(k) for k in ("auc", "brier", "logloss", "accuracy") if k in rj}
        rec["refit"] = rj.get("refit")
        rec["warnings"] = rj.get("warnings", [])[:3]
    else:
        rec["tail"] = out[-500:]
    log(**rec)

print("\n===KC12B_V3_DONE===")

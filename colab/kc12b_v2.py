# KC12b v2 — fixes the three v1 defects (all operator-side, disclosed):
#   (1) prepared file: COMMA+CRLF header on a TAB+LF body (DuckDB read label as VARCHAR,
#       lake stored raw bytes) -> rebuild as a consistent TAB/LF .tsv
#   (2) full-size ingest needs --max-rows above the 10,000,000 DEFAULT CAP (v1's
#       "45M" ingest silently loaded 10M - the warning said so)
#   (3) train config: TrainingConfig requires task+features, forbids extras (seed lives
#       in the manifest) -> v1's {"boosting","selection_metric","budget_seconds","seed"}
#       failed validation instantly on all three rungs
# Then: FULL 45.84M ingest (the real wall test), DuckDB verify, trainer rungs.
import glob
import json
import os
import subprocess
import sys
import time

REPO_URL = "https://github.com/AkhtarXx/AgentML-Studio.git"
STATE = "/content/ladder_v2_state.jsonl"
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


# ---------------- PHASE A: code + data prep fix ----------------
run(f"git -C {WORK} fetch -q origin && git -C {WORK} reset -q --hard origin/main")
head = run(f"git -C {WORK} rev-parse HEAD")[1].strip()
log("pinned_commit", sha=head)

if not os.path.exists("/content/train.tsv"):
    code, out = run("sed -i '1s/,/\\t/g; 1s/\\r$//' /content/train.csv && mv /content/train.csv /content/train.tsv")
    check = run("head -2 /content/train.tsv | cat -A | cut -c1-140")[1]
    log("prep_fixed", code=code, head_check=check)
    if code:
        sys.exit(1)
else:
    log("prep_reused")

# wipe the v1 polluted datasets (mixed-delimiter ingest copies)
run(f"rm -rf {LAKE}/datasets/criteo_colab {LAKE}/datasets/criteo_1000k "
    f"{LAKE}/datasets/criteo_2000k {LAKE}/datasets/criteo_5000k")
log("wiped_v1_datasets")

# ---------------- PHASE B: FULL 45.84M ingest (the real wall test) ----------------
if not glob.glob(f"{LAKE}/datasets/criteo_full/versions/*") and not glob.glob(f"{LAKE}/datasets/criteo_full/*.csv"):
    log("ingest_full_begin", note="default cap was 10M; --max-rows 46000000 to take all 45,840,617")
    t = time.time()
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli ingest "
        f"--name criteo_full --file /content/train.tsv --target label --max-rows 46000000",
        timeout=6 * 3600,
    )
    log("ingest_full_done", code=code, wall_s=round(time.time() - t, 1),
        tail=(out[-600:] if code else out[-200:]))
    if code:
        sys.exit(1)
else:
    log("ingest_full_reused")

code, out = run(
    f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli sql criteo_full "
    f"\"SELECT count(*) AS rows, sum(label) AS clicks FROM data\" 2>&1 | tail -4"
)
log("verify_full_sql", code=code, out=out.strip()[-300:])

# ---------------- PHASE C: trainer rungs (fixed config) ----------------
for rung in (1_000_000, 2_000_000, 5_000_000):
    name = f"crt{rung // 1000}k"
    cfg = f"/content/{name}_config.json"
    with open(cfg, "w") as fh:
        json.dump(CONFIG, fh)
    if not glob.glob(f"{LAKE}/datasets/{name}/*.csv"):
        log("ingest_rung_begin", rung=rung)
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
    log("split_done", rung=rung, code=code, tail=(out[-200:] if code else ""))
    if code:
        continue
    run_json = f"/content/{name}_run.json"
    log("train_rung_begin", rung=rung, budget=CONFIG["budget_seconds"])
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
    if code:
        continue

print("\n===KC12B_V2_DONE===")

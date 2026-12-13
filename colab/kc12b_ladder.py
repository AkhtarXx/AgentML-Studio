# KC12b — Criteo 45.84M COLAB HIGH-MEM LADDER: the Fix Wave 7 field test.
# Runs INSIDE the Colab VM (colab exec -f), driven from WSL via the Colab CLI.
#
# What this measures (every claim priced by KC12 on the 15.4GB local machine):
#   PHASE A  env: repo clone + install + machine envelope (RAM 50.99GB vs local 15.4GB)
#   PHASE B  INGEST 45.84M x 40 FULL: KC12's wall was the run-card byproduct
#            (build_run_card -> get_rows ~3.9KB/row = ~178GB extrapolated; guard-killed
#            at 17.4GB commit). FIX-10 replaced it with a streaming chunked hash
#            (claim: 51MB RSS at 1M rows). If the full ingest completes flat,
#            the "impossible -> disk-bounded" prediction is confirmed.
#   PHASE C  TRAINER LADDER: local ceiling was 500k (1M died in matrix build,
#            2M in row-dict load). With ~51GB: 1M / 2M / 5M rungs, RAM-gated.
#            Wave-7 budget-scaled refit (FIX-9 #6) engages when the refit
#            can't fit the 3600s cap. Sealed AUC + external logloss per rung
#            (binary logloss is still not a selectable metric - KC12 finding).
#   PHASE D  verification: version committed, DuckDB aggregate on the full table
#            (KC12: 15.1s/55MB locally), sealed scores + depth vs the winner
#            anchors (0.44463 FFM; naive constant 0.569534 @ prevalence 0.25666).
#
# State appends to /content/ladder_state.jsonl; final compact JSON printed last.
import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO_URL = "https://github.com/AkhtarXx/AgentML-Studio.git"
REPO_REF = "origin/main"  # wave-7 merged at 08e160d; exact hash recorded at runtime
STATE = "/content/ladder_state.jsonl"
WORK = "/content/agentml"

NAIVE_LOSS = 0.569534  # KC12: optimal constant at prevalence 0.25666
WINNER_LOSS = 0.44463  # KC12 [V]: "3 Idiots" private LB


def log(event, **kw):
    rec = {"event": event, "t": round(time.time() - T0, 1), **kw}
    with open(STATE, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def run(cmd, timeout=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def free_gb():
    return shutil.disk_usage("/content").free / 1024 ** 3


T0 = time.time()
log("start", ram_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 2))

# ---------------- PHASE A: repo + env ----------------
if not os.path.isdir(WORK):
    log("clone_begin")
    code, out = run(f"git clone -q {REPO_URL} {WORK} && git -C {WORK} checkout -q {REPO_REF}")
    log("clone_done", code=code, tail=out[-300:] if code else "")
    if code:
        sys.exit(1)
else:
    run(f"git -C {WORK} fetch -q origin && git -C {WORK} checkout -q {REPO_REF}")
    log("clone_reused")
head = run(f"git -C {WORK} rev-parse HEAD")[1].strip()
log("pinned_commit", sha=head)
code, out = run(f"cd {WORK} && (uv pip install -q --system -e '.[large-tabular,scale]' 2>&1 || pip install -q -e '.[large-tabular,scale]' 2>&1) | tail -2")
log("install_done", code=code, tail=out[-300:] if code else "")
code, out = run(f"cd {WORK} && python -m studio.cli --help >/dev/null 2>&1 && echo CLI_OK")
log("cli_check", ok="CLI_OK" in out)

# ---------------- data gate ----------------
if not os.path.isfile("/content/train.csv"):
    log("fatal", reason="train.csv not present - download did not finish")
    sys.exit(1)
rows = int(run("wc -l < /content/train.csv")[1].strip())
log("data_ready", lines=rows, disk_free_gb=round(free_gb(), 1))

# ---------------- PHASE B: full ingest (the wall) ----------------
lake = f"{WORK}/datalake_colab"
if not glob.glob(f"{lake}/criteo_colab/versions/*"):
    log("ingest_45m_begin", expect="streaming hash keeps RSS flat (KC12 wall was 178GB)")
    t = time.time()
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={lake} python -m studio.cli ingest criteo_colab "
        f"--file /content/train.csv --target label --json",
        timeout=6 * 3600,
    )
    log("ingest_45m_done", code=code, wall_s=round(time.time() - t, 1), tail=out[-500:] if code else out[-300:])
    if code:
        sys.exit(1)
else:
    log("ingest_45m_reused")
vs = sorted(glob.glob(f"{lake}/criteo_colab/versions/*"))
log("lake_versions", versions=[os.path.basename(v) for v in vs])

# ---------------- PHASE C: trainer ladder ----------------
CONFIG = {
    "boosting": True,
    "selection_metric": "auc",
    "budget_seconds": 3600,
    "seed": 0,
}
for rung in (1_000_000, 2_000_000, 5_000_000):
    name = f"criteo_{rung // 1000}k"
    cfg = f"/content/{name}_config.json"
    with open(cfg, "w") as fh:
        json.dump(CONFIG, fh)
    if not glob.glob(f"{lake}/{name}/versions/*"):
        log("ingest_rung_begin", rung=rung)
        t = time.time()
        code, out = run(
            f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={lake} python -m studio.cli ingest {name} "
            f"--file /content/train.csv --target label --max-rows {rung} --json",
            timeout=2 * 3600,
        )
        log("ingest_rung_done", rung=rung, code=code, wall_s=round(time.time() - t, 1))
        if code:
            continue
    else:
        log("ingest_rung_reused", rung=rung)
    man = f"/content/{name}_manifest.json"
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={lake} python -m studio.cli prep split {name} "
        f"--target label --output {man}",
        timeout=2 * 3600,
    )
    log("split_done", rung=rung, code=code)
    if code:
        continue
    run_json = f"/content/{name}_run.json"
    log("train_rung_begin", rung=rung, budget=CONFIG["budget_seconds"])
    t = time.time()
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={lake} python -m studio.cli train {name} "
        f"--manifest {man} --config {cfg} --output {run_json}",
        timeout=4 * 3600,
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
    log(**rec)
    if code:
        continue

# ---------------- PHASE D: verification + depth ----------------
log("verify_begin")
code, out = run(
    f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={lake} python -m studio.cli sql criteo_colab "
    f"--query \"SELECT count(*) AS rows, sum(label) AS clicks FROM criteo_colab\" 2>&1 | tail -5"
)
log("verify_duckdb", code=code, out=out.strip()[-300:])

summary = {
    "machine": {"ram_gb": 50.99, "cpus": 8},
    "naive_logloss": NAIVE_LOSS,
    "winner_logloss": WINNER_LOSS,
    "repo_ref": REPO_REF,
    "state_file": STATE,
}
print("\n===KC12B_SUMMARY_BEGIN===")
print(json.dumps(summary))
print("===KC12B_SUMMARY_END===")

# KC12b v4 — the Criteo NEW-STACK measurement (wave-8/9 tree @ origin/main):
#   string code-maps 469->79 (KC12 finding: the 1M OOM's cause + the tier-scaling's
#   cause), time-aware refit (fix 8: keeps 120/31 when it demonstrably fits),
#   binary logloss selection (KC12 finding: the comp's own metric, now native),
#   optional XGB arm (the classic Criteo battle: lightgbm vs xgboost on hashed
#   categoricals), and a 10M rung envelope probe (disclosed: may OOM at ~52GB
#   estimated on the row-dict path).
# Reuses the v3 lake datasets + split manifests (same splits = apples-to-apples).
import glob
import json
import os
import subprocess
import time

STATE = "/content/ladder_v4_state.jsonl"
WORK = "/content/agentml"
LAKE = f"{WORK}/datalake_colab"
T0 = time.time()

FEATURES = [f"I{i}" for i in range(1, 14)] + [f"C{i}" for i in range(1, 27)]
BASE = {
    "task": "classification",
    "features": FEATURES,
    "boosting": True,
    "selection_metric": "logloss",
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


def train_rung(name, cfg, tag):
    cfg_path = f"/content/{name}_{tag}_config.json"
    with open(cfg_path, "w") as fh:
        json.dump(cfg, fh)
    man = f"/content/{name}_manifest.json"
    if not os.path.exists(man):
        code, out = run(
            f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli prep split {name} "
            f"--target label --output {man}",
            timeout=2 * 3600,
        )
        log("split_done", name=name, tag=tag, code=code)
        if code:
            return
    run_json = f"/content/{name}_{tag}_run.json"
    log("train_begin", name=name, tag=tag)
    t = time.time()
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli train {name} "
        f"--manifest {man} --config {cfg_path} --output {run_json}",
        timeout=5 * 3600,
    )
    rec = {"event": "train_done", "name": name, "tag": tag, "code": code,
           "wall_s": round(time.time() - t, 1)}
    if code == 0 and os.path.isfile(run_json):
        with open(run_json) as fh:
            rj = json.load(fh)
        scores = (rj.get("test") or {}).get("scores") or {}
        rec["selected"] = rj.get("artifact", {}).get("selected") if isinstance(rj.get("artifact"), dict) else None
        rec["scores"] = {k: scores.get(k) for k in
                         ("auc", "brier", "logloss", "gini", "ks", "ece") if k in scores}
        rec["refit"] = rj.get("refit")
        rec["warnings"] = rj.get("warnings", [])[:2] if isinstance(rj.get("warnings"), list) else rj.get("warnings")
    else:
        rec["tail"] = out[-400:]
    log(**rec)


# ---------------- PHASE A: new tree ----------------
run(f"git -C {WORK} fetch -q origin && git -C {WORK} reset -q --hard origin/main")
head = run(f"git -C {WORK} rev-parse HEAD")[1].strip()
log("pinned_commit", sha=head)
code, out = run(f"cd {WORK} && (uv pip install -q --system -e '.[large-tabular,scale,boosting-xgb]' 2>&1 || pip install -q -e '.[large-tabular,scale,boosting-xgb]' 2>&1) | tail -1")
code2, out2 = run(f"cd {WORK} && python -c \"import xgboost; print('xgboost', xgboost.__version__)\"")
log("install_done", code=code, xgb=out2.strip()[:40])

# ---------------- PHASE B: rungs on the new stack (same splits) ----------------
for rung_name in ("crt1000k", "crt2000k", "crt5000k"):
    train_rung(rung_name, BASE, "logloss")

# XGB arm probe at 1M: the classic Criteo battle (pool decides lgbm vs xgb)
train_rung("crt1000k", {**BASE, "boosting_xgb": True}, "xgb")

# ---------------- PHASE C: the 10M envelope probe (disclosed may-OOM) ----------------
if not glob.glob(f"{LAKE}/datasets/crt10000k/*.csv"):
    t = time.time()
    code, out = run(
        f"cd {WORK} && AGENTANALYSE_LAKE_ROOT={LAKE} python -m studio.cli ingest "
        f"--name crt10000k --file /content/train.tsv --target label --max-rows 10000000",
        timeout=2 * 3600,
    )
    log("ingest_10m_done", code=code, wall_s=round(time.time() - t, 1))
if glob.glob(f"{LAKE}/datasets/crt10000k/*.csv"):
    train_rung("crt10000k", BASE, "logloss")

print("\n===KC12B_V4_DONE===")

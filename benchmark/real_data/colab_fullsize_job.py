"""Colab job: FULL-SIZE re-validation of the biggest real datasets (no 100k cap).

Runs ON a Colab runtime (Linux, big RAM). Expects:
  - the harness repo extracted at /content/repo (zip uploaded via ColabFiles)
  - internet (Colab has it) — datasets download directly from their public URLs

For every domain validation JSON in the repo, finds datasets whose rows_seen
exceeded the local 100k cap (or were size-limited), re-downloads, loads at
FULL size, runs the harness, and records: rows, seconds, peak RSS (VmHWM),
routing, gate failures, findings. Writes /content/colab_results/*.json +
summary.json. Excluded: datasets with known P0 span-OOM (Chicago) unless
FIX_SPAN=1.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, "/content/repo")

from benchmark.real_data.runner import download, load_rows, run_harness  # noqa: E402

OUT = "/content/colab_results"
REPO_VAL = "/content/repo/benchmark/real_data"
# Round 5: voucher-span OOM fixed (arithmetic gap scan) — Chicago is now
# INCLUDED as the ultimate before/after proof (it OOM'd at every size in R4).
EXCLUDE: set[str] = set()
MAX_ROWS_OVERRIDE = 2_000_000  # true full-size, sanity ceiling only

os.makedirs(OUT, exist_ok=True)


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return -1.0


def collect_targets() -> list[dict]:
    """Pick capped/size-limited datasets from the domain validation JSONs."""
    targets: list[dict] = []
    for fname in sorted(os.listdir(REPO_VAL)):
        if not fname.endswith("_validation.json"):
            continue
        domain = fname.replace("_validation.json", "")
        with open(os.path.join(REPO_VAL, fname), encoding="utf-8") as f:
            data = json.load(f)
        for ds in data.get("datasets") or []:
            name = (ds.get("name") or "").lower()
            if any(name.startswith(ex) or ex in name for ex in EXCLUDE):
                continue
            url = ds.get("source_url")
            rows_seen = ds.get("rows_seen") or 0
            rows_used = ds.get("rows_used") or 0
            if not url:
                continue
            if rows_seen > rows_used or rows_seen > 100_000:
                targets.append(
                    {
                        "domain": domain,
                        "name": ds.get("name"),
                        "url": url,
                        "rows_seen_local": rows_seen,
                        "rows_used_local": rows_used,
                        "load_kwargs": {
                            k: ds.get(k)
                            for k in ("delimiter", "has_header", "synthetic_header")
                            if ds.get(k) is not None
                        },
                    }
                )
    return targets


def main() -> None:
    targets = collect_targets()
    print(f"targets: {len(targets)}", flush=True)
    summary = []
    for t in targets:
        name = t["name"]
        local_path = f"/content/data_{t['domain']}_{abs(hash(name)) % 99999}.bin"
        print(f"=== {t['domain']}: {name} (local saw {t['rows_seen_local']})", flush=True)
        try:
            download(t["url"], local_path, timeout=600)
            rows, total, member = load_rows(
                local_path, max_rows=MAX_ROWS_OVERRIDE, **t["load_kwargs"]
            )
            print(f"loaded full: {total} rows ({member})", flush=True)
            t0 = time.perf_counter()
            result = run_harness(f"fullsize_{name}", rows)
            result["seconds"] = round(time.perf_counter() - t0, 2)
            result.update(
                {
                    "domain": t["domain"],
                    "source_url": t["url"],
                    "rows_seen_full": total,
                    "rows_used_full": len(rows),
                    "rows_used_local": t["rows_used_local"],
                    "peak_rss_mb": peak_rss_mb(),
                }
            )
            print(
                f"routed={result['routed_industry']} conf={result['confidence']} "
                f"rows={len(rows)} secs={result['seconds']} peakMB={result['peak_rss_mb']}",
                flush=True,
            )
            with open(os.path.join(OUT, f"fullsize_{t['domain']}_{name}.json"), "w") as f:
                json.dump(result, f, indent=1, default=str)
            summary.append(
                {
                    "domain": t["domain"],
                    "name": name,
                    "rows": len(rows),
                    "routed": result["routed_industry"],
                    "seconds": result["seconds"],
                    "peak_rss_mb": result["peak_rss_mb"],
                    "status": "ok",
                }
            )
            del rows, result
        except Exception as e:  # noqa: BLE001 — record failures honestly
            print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
            summary.append(
                {"domain": t["domain"], "name": name, "status": "failed", "error": str(e)[:300]}
            )
        gc.collect()
        if os.path.exists(local_path):
            os.remove(local_path)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()

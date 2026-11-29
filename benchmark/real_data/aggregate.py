"""Aggregate the per-domain real-data validation JSONs into one master capability report.

Defensive against per-agent schema variations (quirk_recall / behavior_recall aliases,
per-variant routing entries). Output: benchmark/real_data/MASTER_VALIDATION_SUMMARY.json
and prints a compact scoreboard.

Run from repo root: python benchmark/real_data/aggregate.py
"""
from __future__ import annotations

import json
import os
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))


def _get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d:
            return d[k]
    return default


def _num(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        return v if 0.0 <= v <= 1.0 else None
    except (TypeError, ValueError):
        return None


def load_domains() -> list[dict[str, Any]]:
    out = []
    for fname in sorted(os.listdir(HERE)):
        if not fname.endswith("_validation.json"):
            continue
        path = os.path.join(HERE, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # unparseable/UTF-16 etc.
            print(f"  ! skipping {fname}: {e}")
            continue
        domain = data.get("domain") or fname.replace("_validation.json", "")
        summary = data.get("summary") or {}
        routing = _num(
            _get(summary, "routing_accuracy", "routing_acc", "routing_accuracy_raw")
        )
        recall = _num(
            _get(summary, "quirk_recall", "behavior_recall", "behavior_recall_raw",
                 "flaw_recall", "recall")
        )
        extra = {}
        for alt in ("routing_accuracy_all_variants",):
            v = _num(summary.get(alt)) if isinstance(summary, dict) else None
            if v is not None:
                extra[alt] = v
        avg_s = _get(summary, "avg_seconds", "avg_seconds_per_harness_run")
        try:
            avg_s = round(float(avg_s), 2) if avg_s is not None else None
        except (TypeError, ValueError):
            avg_s = None
        datasets = data.get("datasets") or []
        surprises = summary.get("surprises") or []
        row = {
            "domain": domain,
            "file": fname,
            "datasets_measured": len(datasets),
            "routing_accuracy": routing,
            "quirk_recall": recall,
            "avg_seconds": avg_s,
            "surprises": surprises,
        }
        row.update(extra)
        out.append(row)
    return out


def main() -> None:
    rows = load_domains()
    if not rows:
        print("no *_validation.json files found")
        return
    routings = [r["routing_accuracy"] for r in rows if r["routing_accuracy"] is not None]
    recalls = [r["quirk_recall"] for r in rows if r["quirk_recall"] is not None]
    secs = [r["avg_seconds"] for r in rows if r["avg_seconds"] is not None]
    overall = {
        "domains": len(rows),
        "datasets_measured_total": sum(r["datasets_measured"] for r in rows),
        "routing_accuracy_avg": round(sum(routings) / len(routings), 3) if routings else None,
        "quirk_recall_avg": round(sum(recalls) / len(recalls), 3) if recalls else None,
        "avg_seconds_avg": round(sum(secs) / len(secs), 2) if secs else None,
    }
    payload = {"overall": overall, "domains": rows}
    out_path = os.path.join(HERE, "MASTER_VALIDATION_SUMMARY.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"domain               routing  recall   avg_s   datasets")
    for r in rows:
        print(
            f"{r['domain']:<20} "
            f"{(r['routing_accuracy'] if r['routing_accuracy'] is not None else '—'):>7} "
            f"{(r['quirk_recall'] if r['quirk_recall'] is not None else '—'):>7} "
            f"{(r['avg_seconds'] if r['avg_seconds'] is not None else '—'):>7} "
            f"{r['datasets_measured']:>8}"
        )
    print("-" * 60)
    print(
        f"OVERALL ({overall['domains']} domains, {overall['datasets_measured_total']} datasets): "
        f"routing {overall['routing_accuracy_avg']} · recall {overall['quirk_recall_avg']} · "
        f"avg {overall['avg_seconds_avg']}s"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

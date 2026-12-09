"""Replayable structural and chronological audits for tabular graph data."""

from collections import Counter
from pydantic import BaseModel, ConfigDict, Field

from libs.harness_core.training_split import normalize_timestamp
from studio.lineage import canonical_json, content_hash
from studio.relational import Snapshot, read_snapshot


class GraphPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nodes: Snapshot
    edges: Snapshot
    node_id: str
    node_type: str
    source: str
    destination: str
    relation: str
    event_time: str
    available_time: str
    cutoff: str
    relation_types: dict[str, tuple[str, str]] = Field(min_length=1)


def _require_fields(rows, fields):
    if len(set(fields)) != len(fields) or not set(fields).issubset(rows[0]):
        raise ValueError("graph field mappings must name distinct snapshot columns")


def audit_graph(lake, plan: GraphPlan) -> dict:
    """Classify valid edges without exposing node identifiers in the report."""
    cutoff = normalize_timestamp(plan.cutoff)
    if cutoff is None:
        raise ValueError("cutoff must be a valid microsecond-exact ISO timestamp")
    nodes, edges = read_snapshot(lake, plan.nodes), read_snapshot(lake, plan.edges)
    _require_fields(nodes, [plan.node_id, plan.node_type])
    _require_fields(edges, [plan.source, plan.destination, plan.relation, plan.event_time, plan.available_time])
    by_id = {}
    for index, row in enumerate(nodes):
        key, kind = row[plan.node_id], row[plan.node_type]
        if not key or not key.strip() or not kind or not kind.strip() or key in by_id:
            raise ValueError(f"node row {index} has a blank ID/type or duplicate ID")
        by_id[key] = kind
    issues, history, later = [], [], []
    seen = set()
    for index, row in enumerate(edges):
        source, dest, relation = row[plan.source], row[plan.destination], row[plan.relation]
        event = normalize_timestamp(row[plan.event_time])
        available = normalize_timestamp(row[plan.available_time])
        identity = (source, dest, relation, event, available)
        if event is None or available is None:
            reason = "invalid_timestamp"
        elif source not in by_id or dest not in by_id:
            reason = "unknown_endpoint"
        elif relation not in plan.relation_types:
            reason = "unknown_relation"
        elif plan.relation_types[relation] != (by_id[source], by_id[dest]):
            reason = "endpoint_type_mismatch"
        elif identity in seen:
            reason = "duplicate_edge"
        else:
            seen.add(identity)
            # Equal times go to evaluation. Late arrivals cannot mark nodes as observed in history.
            target = history if event < cutoff and available < cutoff else later
            target.append((source, dest))
            continue
        issues.append({"edge_index": index, "reason": reason})
    known = {node for edge in history for node in edge}
    cohorts = Counter(sum(node not in known for node in edge) for edge in later)
    return {
        "schema_version": 1, "plan": plan.model_dump(mode="json"), "cutoff": cutoff.isoformat(),
        "node_hash": content_hash(nodes, list(nodes[0])), "edge_hash": content_hash(edges, list(edges[0])),
        "history_edges": len(history), "evaluation_edges": len(later),
        "evaluation_status": "ready" if later else "no_evaluation_edges",
        "cohorts": {"seen_seen": cohorts[0], "seen_new": cohorts[1], "new_new": cohorts[2]},
        "issue_counts": dict(Counter(issue["reason"] for issue in issues)), "issues": issues,
    }


def verify_graph(lake, artifact: dict) -> None:
    replayed = audit_graph(lake, GraphPlan.model_validate(artifact["plan"]))
    if canonical_json(replayed) != canonical_json(artifact):
        raise ValueError("graph audit disagrees with the replayed graph or its source snapshots")

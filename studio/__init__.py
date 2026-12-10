"""AgentML Studio — one-place data workspace.

Ingest (mini data lake + auto data dictionary) → guided preprocessing with
harness guardrails (actions emit reviewable code + lineage) → charts → MCP/CLI.
See CONTRACTS.md for module APIs.

Named `studio` deliberately: an earlier top-level name `platform` shadowed the
Python stdlib module of the same name and was renamed in Round 6 integration.
"""

__version__ = "0.1.0"


def __getattr__(name: str):
    # Lazy: `import studio` stays cheap; `from studio import check, split` loads the harness.
    if name in {"check", "split", "fit", "CheckReport", "TrainedModel"}:
        from studio import notebook

        return getattr(notebook, name)
    if name in {"compare", "CompareReport"}:
        from studio import shift

        return getattr(shift, name)
    if name == "Encoder":
        from studio.encoding import Encoder

        return Encoder
    if name in {"history_features", "asof_join"}:
        from studio import features

        return getattr(features, name)
    if name in {"explore", "ExploreReport"}:
        from studio import eda

        return getattr(eda, name)
    raise AttributeError(f"module 'studio' has no attribute {name!r}")

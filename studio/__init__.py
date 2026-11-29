"""AgentML Studio — one-place data workspace.

Ingest (mini data lake + auto data dictionary) → guided preprocessing with
harness guardrails (actions emit reviewable code + lineage) → charts → MCP/CLI.
See CONTRACTS.md for module APIs.

Named `studio` deliberately: an earlier top-level name `platform` shadowed the
Python stdlib module of the same name and was renamed in Round 6 integration.
"""

__version__ = "0.1.0"

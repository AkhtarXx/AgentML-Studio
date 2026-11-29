"""Domain actions suggested by the harness: leakage drops and PII quarantine."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

from studio.actions._util import (
    code_lines,
    columns_of,
    list_literal,
    py,
    require_columns,
)
from studio.actions.registry import REGISTER


# ---------------------------------------------------------------------------
# Operator-held pseudonymisation key (Round 7 P0.4, L14 F21)
# ---------------------------------------------------------------------------

#: Env var holding the operator's pseudonymisation key. An out-of-band,
#: operator-settable channel — it is NEVER an MCP/agent-settable action param.
PII_KEY_ENV = "AGENTML_PII_KEY"

#: Per-lake key file, relative to the lake root. Auto-generated (32-byte hex)
#: on first use; documented as operator-settable: replace it with your own
#: secret and keep it out of version control, syncs and backups.
PII_KEY_FILENAME = ".pii_key"

#: Private params key the executor uses to hand the resolved secret to this
#: action. Model-supplied copies of this key are dropped by the executor
#: BEFORE the operator-held secret is resolved, so the value only ever
#: travels executor -> action and never reaches lineage, emitted code or the
#: ActionResult the model sees.
PII_SECRET_PARAM = "_pii_secret"

#: Params keys that must never be accepted from MCP/agent-supplied params: a
#: model-settable salt/secret is the same anti-pattern as the model-settable
#: force flag (Round 7 P0.1; L14 F9). A salt that is recorded in lineage
#: leaves low-entropy identifiers (SSN, phone, DOB) brute-forceable, and
#: HIPAA/GDPR treat the output as pseudonymisation, not anonymisation (F21).
PII_FORBIDDEN_PARAMS = ("salt", "secret")


def reject_model_secrets(params: dict) -> None:
    """Raise a clear error when params carry a model-supplied salt/secret.

    Enforced by the action itself (last line of defense) and by the executor
    (before any secret resolution or key-file generation runs).
    """
    for forbidden in PII_FORBIDDEN_PARAMS:
        if forbidden in params:
            raise ValueError(
                f"quarantine_pii: params key {forbidden!r} is not accepted — a "
                "model-settable salt/secret is the same anti-pattern as a "
                "model-settable force flag (Round 7 P0.4, L14 F21): a salt "
                "recorded in lineage leaves low-entropy identifiers (SSN, "
                "phone, DOB) brute-forceable. The HMAC key is operator-held: "
                f"set env {PII_KEY_ENV}, place a secret in the lake file "
                f"<lake-root>/{PII_KEY_FILENAME} (operator-settable), or pass "
                "the operator-only 'pii_secret' argument on the executor API."
            )


def _read_key_file(path: Path) -> str | None:
    """Existing key file content (stripped), or None when absent/empty."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    secret = text.strip()
    return secret or None


def _write_key_file(path: Path, secret: str) -> str:
    """Create the key file exactly once; returns the secret actually in force.

    ``open(..., 'x')`` is an exclusive create: when two processes hit first
    use concurrently, the loser adopts the winner's key instead of diverging.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(secret + "\n")
    except FileExistsError:
        existing = _read_key_file(path)
        if existing:
            return existing
    try:
        os.chmod(path, 0o600)  # best-effort owner-only; a no-op on Windows
    except OSError:
        pass
    return secret


def resolve_pii_secret(
    explicit: str | None = None,
    root: str | os.PathLike[str] | None = None,
) -> tuple[str, str]:
    """Resolve the operator-held HMAC key for ``quarantine_pii(method='hash')``.

    Resolution order (Round 7 P0.4, L14 F21):

    1. ``explicit`` — operator API/CLI channel only (the executor's
       ``pii_secret`` argument); NEVER accepted from MCP/agent-supplied
       action params.
    2. env ``AGENTML_PII_KEY``.
    3. per-lake key file ``<root>/.pii_key`` — auto-generated 32-byte hex on
       first use; documented as operator-settable.

    Returns ``(secret, key_reference)`` where the reference (``"explicit"``,
    ``"env:AGENTML_PII_KEY"``, ``"lake-file:.pii_key"``) is safe to
    record in lineage params and emitted code — the secret itself is not.
    """
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ValueError(
                f"explicit PII secret must be a non-empty string, got {explicit!r}"
            )
        return explicit, "explicit"
    env_secret = os.environ.get(PII_KEY_ENV, "")
    if env_secret.strip():
        return env_secret, f"env:{PII_KEY_ENV}"
    if root is not None:
        key_file = Path(root) / PII_KEY_FILENAME
        existing = _read_key_file(key_file)
        if existing is not None:
            return existing, f"lake-file:{PII_KEY_FILENAME}"
        generated = _write_key_file(key_file, secrets.token_hex(32))
        return generated, f"lake-file:{PII_KEY_FILENAME}"
    raise ValueError(
        "quarantine_pii(method='hash') requires an operator-held secret: set "
        f"env {PII_KEY_ENV}, create the lake key file "
        f"<lake-root>/{PII_KEY_FILENAME} (auto-generated on first use through "
        "the executor), or pass the operator-only 'pii_secret' argument. "
        "Refusing unkeyed pseudonymisation — a bare digest of a low-entropy "
        "identifier is brute-forceable (L14 F21)."
    )


def _hash_secret(params: dict) -> bytes:
    """HMAC key bytes for method='hash'.

    Order: the executor-injected private channel (``PII_SECRET_PARAM`` —
    model-supplied copies are dropped by the executor before it resolves the
    real one), then env ``AGENTML_PII_KEY``. No unkeyed fallback and
    no random key: hashing without an operator-held secret is refused.
    """
    secret = params.get(PII_SECRET_PARAM)
    if secret is None:
        secret = os.environ.get(PII_KEY_ENV, "")
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError(
            "quarantine_pii: method='hash' requires an operator-held secret "
            f"(env {PII_KEY_ENV} or the lake's {PII_KEY_FILENAME} file; the "
            "executor resolves and injects it automatically). Refusing "
            "unkeyed hashing — salted/bare digests of low-entropy "
            "identifiers are brute-forceable pseudonymisation (L14 F21)."
        )
    return secret.encode("utf-8")


def redact_pii_params(params: dict, key_reference: str) -> dict:
    """Lineage-safe view of quarantine_pii hash params (executor-side).

    Records the transform truth — ``method: "hmac-sha256"`` keyed
    pseudonymisation, NOT anonymisation — plus the key REFERENCE. The secret
    itself never reaches lineage params, the emitted code file, or the
    ActionResult the model sees.
    """
    redacted = {
        key: value
        for key, value in params.items()
        if key not in PII_FORBIDDEN_PARAMS and key != PII_SECRET_PARAM
    }
    redacted["method"] = "hmac-sha256"
    redacted["key"] = key_reference
    return redacted


def _mask_value(value) -> str:
    """Keep the last 3 characters visible, star the rest; values of 3
    characters or fewer are fully masked."""
    text = value if isinstance(value, str) else str(value)
    if len(text) <= 3:
        return "*" * len(text)
    return "*" * (len(text) - 3) + text[-3:]


@REGISTER(
    "drop_leakage_columns",
    "domain",
    "Drop leakage columns",
    "Drop leakage columns flagged by the harness (what_to_ignore matches such as 'recoveries'). Same mechanics as drop_columns; kept as a separate action for explicit harness-suggested lineage.",
    {
        "type": "object",
        "properties": {"columns": {"type": "array", "items": {"type": "string"}}},
        "required": ["columns"],
    },
)
class DropLeakageColumns:
    """Leakage removal — the post-processing sanity the harness asks for.
    Rows keep every remaining key."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        names = params.get("columns")
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError(
                "drop_leakage_columns: 'columns' must be a non-empty list of column names"
            )
        if not rows:
            return []
        require_columns(columns_of(rows), names, "drop_leakage_columns")
        drop = set(names)
        return [
            {key: value for key, value in row.items() if key not in drop}
            for row in rows
        ]

    def code(self, params: dict, ctx: dict) -> str:
        return "\n".join(
            code_lines("drop_leakage_columns", ctx)
            + [
                f"df = df.drop(columns={list_literal(params.get('columns'))})",
                "# leakage columns (harness what_to_ignore matches)",
            ]
        )


@REGISTER(
    "quarantine_pii",
    "domain",
    "Quarantine PII",
    "Pseudonymise PII columns (pseudonymisation, NOT anonymisation): "
    "method='mask' keeps only the last 3 characters visible; method='hash' "
    "replaces values with HMAC-SHA256 hex digests keyed by an OPERATOR-HELD "
    "secret (env AGENTML_PII_KEY or the lake's .pii_key file) — stable "
    "for the same key, different per key. Model-supplied salt/secret params "
    "are rejected (a model-settable secret is brute-forceable-in-lineage, "
    "the force-flag anti-pattern).",
    {
        "type": "object",
        "properties": {
            "columns": {"type": "array", "items": {"type": "string"}},
            "method": {
                "type": "string",
                "enum": ["mask", "hash"],
                "description": (
                    "'mask': last 3 chars stay visible ('***789'). 'hash': "
                    "hmac-sha256 keyed pseudonymisation (NOT anonymisation — "
                    "HIPAA/GDPR still treat the output as personal data) with "
                    "an operator-held secret resolved out-of-band (env "
                    "AGENTML_PII_KEY, the lake's operator-settable "
                    ".pii_key file, or the operator-only API secret); never "
                    "a model-supplied salt"
                ),
            },
        },
        "required": ["columns"],
    },
)
class QuarantinePii:
    """PII pseudonymisation (NOT anonymisation). mask: last 3 characters stay
    visible ('***789' for 6 characters), shorter values are fully starred.
    hash: HMAC-SHA256 keyed pseudonymisation — stable for the same
    operator-held key, different per key; the key is resolved out-of-band
    (explicit operator secret -> env AGENTML_PII_KEY -> the lake's
    auto-generated, operator-settable .pii_key file) and NEVER taken from
    model-supplied params (salt/secret there are rejected). Under GDPR/HIPAA
    the output remains personal data. None passes through in both modes;
    rows lacking a target column are unchanged."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        columns = params.get("columns")
        method = params.get("method", "mask")
        if not isinstance(columns, (list, tuple)) or not columns:
            raise ValueError("quarantine_pii: 'columns' must be a non-empty list of column names")
        if method not in ("mask", "hash"):
            raise ValueError(f"quarantine_pii: 'method' must be 'mask' or 'hash', got {method!r}")
        reject_model_secrets(params)
        if not rows:
            return []
        require_columns(columns_of(rows), columns, "quarantine_pii")
        targets = set(columns)
        secret_bytes = _hash_secret(params) if method == "hash" else None
        out = []
        for row in rows:
            new_row = dict(row)
            for column, value in row.items():
                if column in targets and value is not None:
                    if method == "mask":
                        new_row[column] = _mask_value(value)
                    else:
                        digest = hmac.new(
                            secret_bytes,
                            str(value).encode("utf-8"),
                            hashlib.sha256,
                        ).hexdigest()
                        new_row[column] = digest
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        columns = params.get("columns") or []
        method = params.get("method", "mask")
        lines = code_lines("quarantine_pii", ctx)
        if method == "mask":
            lines.extend(
                [
                    "def _mask(v):",
                    "    s = str(v)",
                    "    return '*' * len(s) if len(s) <= 3 else '*' * (len(s) - 3) + s[-3:]",
                ]
            )
            for column in columns:
                lines.append(f"df[{py(column)}] = df[{py(column)}].map(_mask)")
        else:
            key_ref = params.get("key")
            if not isinstance(key_ref, str) or not key_ref:
                key_ref = f"env:{PII_KEY_ENV}"
            lines.extend(
                [
                    "# method: hmac-sha256 — keyed PSEUDONYMISATION, not anonymisation.",
                    "# The operator-held secret is resolved out-of-band and is never",
                    f"# recorded in emitted code. key reference: {key_ref}",
                ]
            )
            if key_ref.startswith("lake-file"):
                lines.extend(
                    [
                        "import hashlib, hmac",
                        "# lake key file (operator-settable), at your lake root:",
                        f"key = open({py(PII_KEY_FILENAME)}, encoding='utf-8')"
                        ".read().strip().encode('utf-8')",
                    ]
                )
            else:
                lines.extend(
                    [
                        "import hashlib, hmac, os",
                        f"key = os.environ[{py(PII_KEY_ENV)}].encode('utf-8')",
                    ]
                )
            for column in columns:
                lines.append(
                    f"df[{py(column)}] = df[{py(column)}].map("
                    "lambda v: hmac.new(key, str(v).encode('utf-8'), hashlib.sha256).hexdigest())"
                )
        return "\n".join(lines)

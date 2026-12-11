# AgentML Studio — Threat Model & Security Posture

This is the published threat model for the Studio workspace and its MCP server — the surface where
untrusted data values, untrusted file paths, and model-provided tool arguments meet platform code.
We publish it because our own security review concluded the engineering was done and invisible:
the attack classes below are real, tested, and "nobody outside the repo can see them."
<!-- docs/research/2026-practitioner-research/expert-reviews/R4_security_engineer.md #2 ("publish the threat model");
     R7_IMPLEMENTATION_REVIEW.md §5.3 (slate 0.7's missing second half: "publish the threat model"). Scope: Studio + MCP. -->

---

## 1. Trust boundary

- **Untrusted:** ingested data values (cells, headers, file names, URLs), the SQL an agent
  writes, and every tool argument a model supplies.
- **Trusted:** the platform code, the operator (environment variables, key files, the CLI), and
  the host running the server.
- **The design bet:** data can be malicious; it must never become instructions or code. The model
  *proposes* typed actions; the guarded executor — not the model — runs them.

---

## 2. Attack classes addressed

| # | Attack class | Shipped defense | Evidence |
| :-- | :--- | :--- | :--- |
| 1 | **Prompt injection through data values** | Deterministic ingest scan of stored rows: one capped regex pass per cell flags instruction-like patterns ("ignore previous", "disregard above", "system prompt", "you must", "exfiltrat", "send this to"), URLs, markdown-image markup, and formula leads. Emits a WARNING finding with per-column counts and **masked** samples — raw cell text never reaches tool output. | `tests/test_studio_security.py` §2; R4 sheet #2 |
| 2 | **CSV formula injection** | The studio's single CSV writer neutralizes formula-leading cells with a quote prefix; idempotent across versions; numeric cells never touched; per-version egress. | `tests/test_studio_security.py` §1; R4 #2 |
| 3 | **SSRF, including DNS rebinding** | One outbound channel total (URL ingest). Scheme check precedes resolution; private/loopback/link-local targets refused; optional host allowlist; every redirect hop re-validated. **Wave 0 added IP pinning**: the first DNS resolution inside the download window is recorded and connect-time lookups are served the *validated* addresses, so a rebinding resolver cannot answer validation with a public IP and the download with a private one. | `tests/test_studio_security.py` §6 + `tests/test_wave0_lake.py` (rebind e2e, pin/restore, per-hop revalidation); R4 #2 delta; IMPL_LAKE_report item 1 |
| 4 | **Path traversal** (junctions, Windows 8.3 short names, `..`, symlinks, zip members) | Ingest-root confinement refuses sibling-prefix, `..`, symlink, and junction escapes; 8.3 names are resolved *before* confinement; zip member names stay archive keys and are never extracted to disk. | `tests/test_studio_security.py` §4–5; R4 #2 |
| 5 | **PII exposure** | `quarantine_pii` hashes with operator-keyed HMAC-SHA256; the key resolves only from an operator secret, `AGENTML_PII_KEY`, or the lake's operator-settable `.pii_key` file — never from the model, never unkeyed. Honestly labeled *pseudonymisation, not anonymisation* (HIPAA/GDPR treat it so). | `tests/test_pii_hardening.py`; `studio/actions/domain.py`; R4 inputs |
| 6 | **Model-supplied secrets** | `reject_model_secrets` refuses agent-provided `salt`/`secret` params: a model-settable salt recorded in lineage leaves low-entropy identifiers (SSN, phone, DOB) brute-forceable — the same anti-pattern as a model-settable force flag. | `studio/actions/domain.py`; round-7 research (P0.4, L14 F21) |
| 7 | **Model-settable destructive override** | `force` is stripped from the model-facing MCP schema and gated by the operator's `AGENTML_ALLOW_FORCE` env var; MCP tool annotations advertise read-only/destructive posture. Ecosystem evidence for the rule: an injected delete executed in **479/960** agent runs when fallback flags are model-settable. | `studio/mcp_server.py`; round-7 security research L14 F9 |
| 8 | **Answer-smuggling / provenance red flags** | Instruction-like content in data surfaces as visible findings; file provenance is recorded at registration (`lake_registered_from`). **Honest gap:** a hash-shaped identifier column — the PetFinder pattern of smuggling target answers into an external dataset's ID column — is a reviewed, documented *next step*, not yet a shipped gate. | R4 #4 (verdict: IMPLEMENT NEXT); Report 16 F7 |

---

## 3. The execution model that keeps the attack surface narrow

These structural choices are why the classes above stay narrow in the first place:

- **Fixed 30-action catalog, no free-form execution.** Agents pick typed actions with schemas;
  data values never select actions, paths, or overrides. Blocked actions still record lineage.
- **Sandboxed queries.** `query_dataset` runs a single read-only SELECT in DuckDB confined to one
  Parquet sidecar: `enable_external_access = false`, `allowed_paths` pinned to that file,
  `lock_configuration`, memory + thread caps, bounded row counts.
- **One egress channel, statically proven.** A source-level test asserts the studio modules contain
  no outbound calls anywhere else; the single URL channel is SSRF-guarded and (Wave 0) IP-pinned.
- **Tamper-evident everything.** Every applied action produces a versioned dataset in a hash-chained
  lineage; the engine fingerprint stamps dependency versions (duckdb, lightgbm, numpy, pandas,
  scikit-learn) so replays under a drifted environment are detectable.
  <!-- IMPL_LAKE_report items 1, 4; R7 review B.6 (identical five-package stamp in trainer and lake) -->
- **Operator-only force.** Destructive overrides exist, but only out-of-band, via operator
  environment or the human CLI — never a model-settable argument.
- **7 tested attack classes** pinned by `tests/test_studio_security.py` (formula injection; ingest
  prompt-injection scan; the no-outbound-comms invariant; ingest-root confinement incl. junctions,
  8.3 names, `..`, symlinks; zip member names; SSRF; emitted-code quoting fuzz), plus PII
  hardening tests and the Wave 0 DNS-rebinding tests.
  <!-- R4 #2 ("7 tested attack classes"); test file sections verified in this tree -->

---

## 4. Honest limits — what we do not claim

- **"Detects and masks" is not "immune."** The ingest scan is deterministic pattern matching: it
  flags and masks instruction-like content; it does not semantically understand payloads, and it
  does not make an LLM host that consumes our tool output immune. The safe phrasing is exactly:
  *data cannot become instructions or code; no free-form exec; no egress* — we never say
  "injection-proof."
  <!-- R4 #2 RISK, verbatim discipline: "say 'data cannot become instructions or code; no free-form exec; no egress,' not 'injection-proof'" -->
- **The DNS pin is process-global for the download window.** The resolver interception is scoped to
  the `register_url` download and always restored (including on exceptions), but while active it is
  process-wide — documented in the code's own docstring as the price of not touching the shared
  download helper.
  <!-- IMPL_LAKE_report item 1 "Honest scope note"; R7 review §2.3 item 0.7a -->
- **Pattern caps cut both ways.** The scan caps per-cell text and bounds its verdict cache; a
  determined adversary may craft payload families the patterns do not match. The defense-in-depth
  is that data has no execution or egress surface to reach regardless of what the scan misses.
- **Not covered here:** a malicious host environment (compromised OS or machine), user-supplied
  model weights, model behavior outside our tool surface (the LLM host itself), and the HTTP plane
  of the 9 harness microservices (internal FastAPI services; this page covers the Studio
  workspace + MCP server). The operator is inside the trust boundary: whoever sets
  `AGENTML_PII_KEY`, `AGENTML_ALLOW_FORCE`, and the MCP root must be trusted.
- **Sending data to any LLM API is a disclosure** under HIPAA/GDPR — BAAs/DPAs are prerequisites.
  Tool outputs carry masked sample values and PII columns can be quarantined, but the operator
  remains responsible for what data enters the lake and which provider receives tool results.
  <!-- round-7 security research L14 F19–F21 (LLM disclosure; PII hashing = pseudonymisation, not anonymisation);
       masked samples verified in tests/test_studio_security.py §2; README: "Tool results, including redacted sample values, are sent to the provider you choose." -->
- **This page is a dated snapshot.** The defenses cited are pinned by tests; if code and page
  drift apart, the tests win and the page gets rewritten — that is the whole point of publishing
  it next to the methodology.
  <!-- companion page: docs/METHODOLOGY.md (claim-trace discipline) -->

---

## 5. Sources

| Reference | What it backs |
| :--- | :--- |
| `docs/research/2026-practitioner-research/expert-reviews/R4_security_engineer.md` | The attack-class basis; verdicts on each defense (ALREADY HAVE / deltas); the safe-phrasing rule; the "publish it" conclusion |
| `docs/research/2026-practitioner-research/expert-reviews/implementation/IMPL_LAKE_report.md` | Wave 0 SSRF IP pinning design + process-global scope note; dependency-stamped engine fingerprint |
| `docs/research/2026-practitioner-research/expert-reviews/implementation/R7_IMPLEMENTATION_REVIEW.md` | Independent confirmation of the pinning tests; the missing-threat-model finding this page resolves |
| `docs/research/round7/14_security_privacy_governance.md` | The 479/960 injected-delete evidence behind operator-only force; PII pseudonymisation caveat; LLM-disclosure requirements |
| `tests/test_studio_security.py`, `tests/test_pii_hardening.py`, `tests/test_wave0_lake.py` | The 7 pinned attack classes; PII hardening; DNS-rebinding pinning |
| `studio/datalake.py`, `studio/mcp_server.py`, `studio/actions/domain.py` | The shipped defenses described in §2–§3 |

The claims-and-numbers counterpart of this page is
[`docs/METHODOLOGY.md`](./METHODOLOGY.md).

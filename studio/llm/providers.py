"""LLM provider credentials, model catalogs and the user's chosen model.

Three providers, each authenticated with the user's own API credentials:

* ``cloudflare`` - Workers AI (account id + API token), OpenAI-compatible chat endpoint.
* ``openai``     - OpenAI API key.
* ``anthropic``  - Claude API key, or an ``ant auth login`` profile picked up by the SDK.

Consumer subscriptions (ChatGPT Plus/Pro, Claude Pro/Max) are not API credentials and are
not accepted here; subscription users run AgentML through its MCP server inside their
own Claude / ChatGPT client instead (``python -m studio.cli mcp``).

API keys live in the OS credential store (Windows Credential Manager, macOS Keychain, Linux
Secret Service) or in environment variables, which win; ``~/.agentml/credentials.json`` keeps
only non-secret fields such as the Cloudflare account id.
They are never printed: :func:`status` shows only a masked tail.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

PROVIDERS = ("cloudflare", "openai", "anthropic")
CONFIG_DIR_ENV = "AGENTML_CONFIG_DIR"

# Environment variables override stored values, per provider and field.
_ENV = {
    "cloudflare": {"api_key": "CLOUDFLARE_API_TOKEN", "account_id": "CLOUDFLARE_ACCOUNT_ID"},
    "openai": {"api_key": "OPENAI_API_KEY"},
    "anthropic": {"api_key": "ANTHROPIC_API_KEY"},
}
DEFAULT_MODELS = {
    "cloudflare": "@cf/openai/gpt-oss-120b",
    "openai": "gpt-5",
    "anthropic": "claude-opus-5-5",
}
CLOUDFLARE_API = "https://api.cloudflare.com/client/v4/accounts/{account_id}"


def config_dir() -> Path:
    return Path(os.environ.get(CONFIG_DIR_ENV) or Path.home() / ".agentml")


def _path(name: str) -> Path:
    return config_dir() / name


def _read(name: str) -> dict[str, Any]:
    path = _path(name)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(name: str, data: dict[str, Any]) -> None:
    path = _path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)  # shortcut: POSIX bits only; Windows relies on the per-user home ACL
    tmp.replace(path)


def _require_provider(provider: str) -> str:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose one of {', '.join(PROVIDERS)}")
    return provider


def _secret_name(provider: str) -> str:
    return f"llm-api-key:{provider}"


def credentials(provider: str) -> dict[str, str]:
    """Stored credentials with environment overrides applied."""
    from studio.token_store import load_secret

    data = _read("credentials.json")
    stored = dict(data.get(_require_provider(provider), {}))
    if "api_key" in stored:
        # Older installs kept the key in this JSON file: move it into the OS keyring once.
        _store_key(provider, stored.pop("api_key"))
        stored["api_key_in"] = "keyring"
        data[provider] = dict(stored)
        _write("credentials.json", data)
    if stored.get("api_key_in") == "keyring":
        key = load_secret(_secret_name(provider))
        if key:
            stored["api_key"] = key
    stored.pop("api_key_in", None)
    for field, env in _ENV[provider].items():
        if os.environ.get(env):
            stored[field] = os.environ[env]
    return stored


def save_credentials(provider: str, api_key: str, account_id: str | None = None) -> None:
    _require_provider(provider)
    if not api_key.strip():
        raise ValueError("API key is empty")
    if provider == "cloudflare" and not (account_id or "").strip():
        raise ValueError("Cloudflare needs an account id as well as the API token")
    data = _read("credentials.json")
    _store_key(provider, api_key.strip())
    entry = {"api_key_in": "keyring"}
    if account_id:
        entry["account_id"] = account_id.strip()
    data[provider] = entry
    _write("credentials.json", data)


def _store_key(provider: str, api_key: str) -> None:
    """API keys live in the OS credential store (Credential Manager / Keychain / Secret Service)."""
    from studio.token_store import save_secret

    save_secret(_secret_name(provider), api_key)


def forget_credentials(provider: str) -> bool:
    from studio.token_store import delete_secret

    data = _read("credentials.json")
    removed = data.pop(_require_provider(provider), None) is not None
    delete_secret(_secret_name(provider))
    _write("credentials.json", data)
    return removed


def parse_cloudflare_dashboard_file(path: str | Path) -> tuple[str, str]:
    """(account_id, api_token) from text copied out of the Cloudflare token-created page."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]

    def value_after(label: str) -> str:
        try:
            start = lines.index(label) + 1
        except ValueError as exc:
            raise ValueError(f"{path}: no '{label}' line; pass --account-id and the token instead") from exc
        return next(line for line in lines[start:] if line)

    return value_after("Account ID"), value_after("Your API Token")


def is_configured(provider: str) -> bool:
    creds = credentials(provider)
    if provider == "cloudflare":
        return bool(creds.get("api_key") and creds.get("account_id"))
    if provider == "anthropic" and not creds.get("api_key"):
        # The SDK also resolves ANTHROPIC_AUTH_TOKEN and `ant auth login` profiles.
        return bool(os.environ.get("ANTHROPIC_AUTH_TOKEN")) or (Path.home() / ".config" / "anthropic").exists()
    return bool(creds.get("api_key"))


def _mask(secret: str | None) -> str | None:
    return None if not secret else f"...{secret[-4:]}"


def status() -> list[dict[str, Any]]:
    choice = selected()
    return [
        {
            "provider": provider,
            "configured": is_configured(provider),
            "key": _mask(credentials(provider).get("api_key")),
            "selected": choice.get("provider") == provider,
            "model": choice.get("model") if choice.get("provider") == provider else DEFAULT_MODELS[provider],
        }
        for provider in PROVIDERS
    ]


def selected() -> dict[str, str]:
    return _read("settings.json").get("llm", {})


def select(provider: str, model: str) -> None:
    _require_provider(provider)
    if not model.strip():
        raise ValueError("model is empty")
    settings = _read("settings.json")
    settings["llm"] = {"provider": provider, "model": model.strip()}
    _write("settings.json", settings)


def resolve(provider: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Provider and model to use: explicit arguments, then the saved choice, then defaults."""
    choice = selected()
    provider = _require_provider(provider or choice.get("provider") or "anthropic")
    if model is None:
        model = choice.get("model") if choice.get("provider") == provider else DEFAULT_MODELS[provider]
    if not is_configured(provider):
        raise ValueError(
            f"{provider} has no credentials; run `python -m studio.cli llm login --provider {provider}`"
        )
    return provider, model


# ---------------------------------------------------------------------- model catalogs

def list_models(provider: str, search: str | None = None) -> list[dict[str, Any]]:
    """Chat-capable models the user's credentials can call, newest catalog from the provider."""
    _require_provider(provider)
    if provider == "cloudflare":
        models = _cloudflare_models()
    elif provider == "openai":
        models = _openai_models()
    else:
        models = _anthropic_models()
    if search:
        needle = search.lower()
        models = [m for m in models if needle in m["id"].lower() or needle in (m.get("description") or "").lower()]
    return models


def _cloudflare_models() -> list[dict[str, Any]]:
    creds = credentials("cloudflare")
    url = CLOUDFLARE_API.format(account_id=creds["account_id"]) + "/ai/models/search"
    headers = {"Authorization": f"Bearer {creds['api_key']}"}
    models, page = [], 1
    while True:
        response = httpx.get(url, params={"task": "Text Generation", "per_page": 100, "page": page},
                             headers=headers, timeout=30)
        response.raise_for_status()
        body = response.json()
        if not body.get("success"):
            raise RuntimeError(f"Cloudflare model search failed: {body.get('errors')}")
        for item in body.get("result") or []:
            props = {p.get("property_id"): p.get("value") for p in item.get("properties") or []}
            models.append({
                "id": item["name"],
                "description": (item.get("description") or "")[:160],
                "tools": str(props.get("function_calling", "")).lower() == "true",
                "context_window": props.get("context_window"),
                "paid_only": str(props.get("require_workers_paid", "")).lower() == "true",
            })
        info = body.get("result_info") or {}
        if not body.get("result") or page * info.get("per_page", 100) >= info.get("total_count", 0) \
                or len(body["result"]) < info.get("per_page", 100):
            break
        page += 1
    # Tool calling is what the agent loop needs, so those models come first.
    return sorted(models, key=lambda m: (not m["tools"], m["id"]))


def _openai_models() -> list[dict[str, Any]]:
    from openai import OpenAI

    client = OpenAI(api_key=credentials("openai")["api_key"])
    chat_prefixes = ("gpt-", "o1", "o3", "o4", "chatgpt-")
    return sorted(
        ({"id": m.id, "description": "", "tools": True} for m in client.models.list()
         if m.id.startswith(chat_prefixes) and not any(x in m.id for x in ("audio", "realtime", "tts", "transcribe", "image", "search"))),
        key=lambda m: m["id"],
        reverse=True,
    )


def _anthropic_models() -> list[dict[str, Any]]:
    import anthropic

    client = _anthropic_client(anthropic)
    return [
        {"id": m.id, "description": m.display_name, "tools": True,
         "context_window": getattr(m, "max_input_tokens", None)}
        for m in client.models.list()
    ]


def _anthropic_client(anthropic: Any) -> Any:
    key = credentials("anthropic").get("api_key")
    # Zero-arg client resolves ANTHROPIC_AUTH_TOKEN and `ant auth login` profiles.
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()

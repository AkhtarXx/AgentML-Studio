"""Keep tests away from the developer's real ~/.agentml (LLM keys, warehouse profiles)."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_agentml_config(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("AGENTML_CONFIG_DIR", str(tmp_path_factory.mktemp("agentml_config")))


@pytest.fixture(autouse=True)
def _in_memory_secret_store(monkeypatch):
    """Tests never write to the developer's real Credential Manager / Keychain."""
    import studio.token_store as token_store

    secrets: dict[str, str] = {}
    monkeypatch.setattr(token_store, "save_secret", lambda name, value: secrets.__setitem__(name, value))
    monkeypatch.setattr(token_store, "load_secret", lambda name: secrets.get(name))
    monkeypatch.setattr(token_store, "delete_secret", lambda name: secrets.pop(name, None))
    return secrets

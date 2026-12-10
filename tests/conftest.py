"""Keep tests away from the developer's real ~/.agentml (LLM keys, warehouse profiles)."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_agentml_config(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("AGENTML_CONFIG_DIR", str(tmp_path_factory.mktemp("agentml_config")))

"""Wave 0 lake/security tests (agent: wave0-lake) — SSRF IP pinning + dependency-stamped
engine fingerprint, both in studio/datalake.py.

Item 1 — DNS-rebinding pinning: ``register_url`` wraps the single outbound
download in ``_pinned_dns()``, so connect-time resolution is served the
addresses ``check_public_url`` validated — per request AND per redirect hop.
The rebinding adversary answers a PUBLIC address to the validation query and a
PRIVATE one to the connect query; the pinned request may only ever go to the
validated address. Fully offline: the resolver is monkeypatched and the
stdlib HTTP connect method resolves-then-refuses instead of dialing.

Item 4 — ``_engine_fingerprint`` folds in installed versions of the direct
numeric/data-engine dependencies (sorted, present-ones-only): a changed
dependency version changes the fingerprint and invalidates the runs cache
ONCE — the cache working as designed.
"""
from __future__ import annotations

import importlib.metadata
import socket
import http.client  # tests may reference the stdlib client; studio sources may not

import pytest

import studio.datalake as datalake_module
from studio.datalake import (
    DataLake,
    _dependency_versions,
    _engine_fingerprint,
    _pinned_dns,
    check_public_url,
)


# ---------------------------------------------------------------------------
# Item 1 — SSRF DNS-rebinding pinning
# ---------------------------------------------------------------------------

_PUBLIC_IP = "93.184.216.34"
_REBIND_IP = "10.66.6.6"  # the private answer the attacker's DNS serves at connect time


def _rebinding_resolver(resolutions: list[str]):
    """First query (validation) answers public; every later query answers private."""

    def resolver(host, *args, **kwargs):
        resolutions.append(str(host))
        ip = _PUBLIC_IP if len(resolutions) == 1 else _REBIND_IP
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

    return resolver


def test_dns_rebinding_connects_only_to_the_validated_ip(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Validation resolves a public IP; connect-time resolution would re-resolve to
    a private IP (the rebinding attack). With pinning, the rebind answer is never
    consulted and the connection may only target the validated address."""
    resolutions: list[str] = []
    connect_targets: list[tuple] = []

    def refuse_after_resolving(self):
        # resolve exactly like the real stdlib connect path (getaddrinfo loop),
        # record the sockaddr it would dial, then refuse — offline, no socket
        for _af, _socktype, _proto, _canonname, sockaddr in socket.getaddrinfo(
            self.host, self.port, 0, socket.SOCK_STREAM
        ):
            connect_targets.append(sockaddr)
        raise OSError("offline test: no real connection")

    monkeypatch.setattr(socket, "getaddrinfo", _rebinding_resolver(resolutions))
    monkeypatch.setattr(http.client.HTTPConnection, "connect", refuse_after_resolving)

    lake = DataLake(root=tmp_path / "lake")
    with pytest.raises(OSError, match="offline test"):
        lake.register_url("rebind", "http://rebind.test/data.csv")

    # the resolver answered exactly ONE query (check_public_url's validation);
    # the connect-time query was served the pinned, validated answer instead
    assert resolutions == ["rebind.test"]
    assert connect_targets and all(target[0] == _PUBLIC_IP for target in connect_targets)
    assert all(target[0] != _REBIND_IP for target in connect_targets)


def test_pinned_dns_pins_first_resolution_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside the guard the first resolution of a host is the pinned answer for
    every later resolution of the same host (case/bracket-insensitive keying):
    same validated ADDRESS, with the caller's requested PORT honoured (the
    validation query resolves portless). The real resolver is restored on exit."""
    calls: list[str] = []

    def counting_resolver(host, *args, **kwargs):
        calls.append(str(host))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (_PUBLIC_IP, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", counting_resolver)
    with _pinned_dns():
        first = socket.getaddrinfo("host.test")
        second = socket.getaddrinfo("HOST.test", 443, 0, socket.SOCK_STREAM)
        assert [info[4][0] for info in first] == [_PUBLIC_IP]
        assert [info[4][0] for info in second] == [_PUBLIC_IP]  # same pinned address
        assert second[0][4][1] == 443  # the requested port is honoured at connect time
        assert calls == ["host.test"]  # consulted once; the pin served the rest
    assert socket.getaddrinfo is counting_resolver  # restored
    socket.getaddrinfo("host.test")
    assert calls == ["host.test", "host.test"]  # real (test) resolver in charge again


def test_pinned_dns_revalidates_each_hop_and_refuses_private_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-hop semantics: a NEW redirect target resolves + validates + pins fresh;
    the SAME host re-validates its pinned addresses; a private target is refused."""
    answers = {"good.test": _PUBLIC_IP, "internal.test": "10.0.0.9"}

    def selective_resolver(host, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answers[str(host)], 0))]

    monkeypatch.setattr(socket, "getaddrinfo", selective_resolver)
    with _pinned_dns():
        check_public_url("http://good.test/a.csv")  # validated + pinned
        check_public_url("http://good.test/b.csv")  # later hop, same host: pin re-validated
        with pytest.raises(ValueError, match="non-public"):
            check_public_url("http://internal.test/b.csv")  # new hop target: refused


def test_pinned_dns_restores_resolver_when_body_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure inside the download window still restores the real resolver."""

    def real_resolver(host, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (_PUBLIC_IP, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", real_resolver)
    with pytest.raises(RuntimeError):
        with _pinned_dns():
            raise RuntimeError("boom")
    assert socket.getaddrinfo is real_resolver


def test_pinned_dns_leaves_unrelated_hosts_unpinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolutions of other hostnames inside the window fall through to the real
    resolver (recorded only once they are first seen) and are never served a
    different host's pin."""
    seen: list[str] = []

    def resolver(host, *args, **kwargs):
        seen.append(str(host))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (_PUBLIC_IP, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    with _pinned_dns():
        check_public_url("http://a.test/x.csv")
        check_public_url("http://b.test/y.csv")
        assert seen == ["a.test", "b.test"]  # each host resolved exactly once, then pinned


# ---------------------------------------------------------------------------
# Item 4 — engine-fingerprint dependency stamping
# ---------------------------------------------------------------------------


def test_fingerprint_folds_in_dependency_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed dependency version changes the fingerprint (so cached runs made
    under a different environment never silently match)."""
    _engine_fingerprint.cache_clear()
    try:
        before = _engine_fingerprint()
        monkeypatch.setattr(
            datalake_module, "_dependency_versions", lambda: {"duckdb": "9.9.9", "numpy": "1.0"}
        )
        _engine_fingerprint.cache_clear()
        changed = _engine_fingerprint()
        assert changed != before
        monkeypatch.setattr(datalake_module, "_dependency_versions", lambda: {})
        _engine_fingerprint.cache_clear()
        stripped = _engine_fingerprint()
        assert stripped != changed and stripped != before
    finally:
        # drop any value computed under the patch; the next caller recomputes clean
        _engine_fingerprint.cache_clear()


def test_dependency_versions_are_present_ones_sorted() -> None:
    versions = _dependency_versions()
    assert list(versions) == sorted(versions)  # deterministic ordering
    for name, version in versions.items():
        assert isinstance(version, str) and version  # importlib.metadata strings


def test_dependency_versions_skip_absent_extras(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment without the optional extras still fingerprints (present-ones-only)."""

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert _dependency_versions() == {}


def test_dependency_change_invalidates_runs_cache_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented invalidation path: a changed dependency version re-keys the
    runs cache ONCE (cache miss -> re-run -> re-cached), not forever."""
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("deps", [{"x": 1}, {"x": 2}, {"x": 3}])
    assert lake.run_harness("deps")["cached"] is True  # seeded at registration

    monkeypatch.setattr(
        datalake_module, "_dependency_versions", lambda: {"numpy": "99.0.0"}
    )
    _engine_fingerprint.cache_clear()
    rerun = lake.run_harness("deps")
    assert rerun["cached"] is False  # invalidated once: the engine changed under the cache
    assert lake.run_harness("deps")["cached"] is True  # ...and exactly once: re-cached
    _engine_fingerprint.cache_clear()

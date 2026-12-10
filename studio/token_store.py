"""Windows Credential Manager keyring that can hold OAuth tokens larger than one credential.

A single Windows credential blob is capped at 2560 bytes, but Snowflake OAuth access and
refresh tokens are larger, so the stock ``keyring`` backend fails with CredWrite error 1783
and the connector opens the browser on every connection. This backend splits a secret
across numbered credentials; each piece is still DPAPI-encrypted by Windows.
"""

from __future__ import annotations

import sys

_CHUNK_CHARS = 1200  # blobs are UTF-16: 1200 chars = 2400 bytes < 2560
_PREFIX = "agentml"


def install_for_snowflake() -> None:
    """Make the Snowflake connector cache tokens in chunked credentials (Windows only)."""
    if sys.platform != "win32":
        return  # macOS Keychain has no such limit; Linux uses the connector's file cache
    import keyring

    if not isinstance(keyring.get_keyring(), ChunkedWinCredKeyring):
        keyring.set_keyring(ChunkedWinCredKeyring())


_SECRET_SERVICE = "agentml-studio"


def _keyring():
    try:
        import keyring
    except ImportError:
        raise ValueError("Install the warehouse extra (it includes keyring) to store tokens") from None
    if sys.platform == "win32" and not isinstance(keyring.get_keyring(), ChunkedWinCredKeyring):
        keyring.set_keyring(ChunkedWinCredKeyring())
    return keyring


def save_secret(name: str, value: str) -> None:
    """Store a secret in the OS credential store (Credential Manager / Keychain / Secret Service)."""
    _keyring().set_password(_SECRET_SERVICE, name, value)


def load_secret(name: str) -> str | None:
    return _keyring().get_password(_SECRET_SERVICE, name)


def delete_secret(name: str) -> None:
    try:
        _keyring().delete_password(_SECRET_SERVICE, name)
    except Exception:  # absent secrets are fine; keyring backends raise different types
        pass


try:
    from keyring.backend import KeyringBackend
except ImportError:  # keyring is an optional dependency (snowflake secure-local-storage)
    KeyringBackend = object  # type: ignore[assignment,misc]


class ChunkedWinCredKeyring(KeyringBackend):
    priority = 1  # never auto-selected; installed explicitly by install_for_snowflake

    @staticmethod
    def _target(service: str, username: str, part: str) -> str:
        return f"{_PREFIX}:{service}:{username}:{part}"

    def _read(self, target: str) -> str | None:
        import pywintypes
        import win32cred

        try:
            credential = win32cred.CredRead(Type=win32cred.CRED_TYPE_GENERIC, TargetName=target)
        except pywintypes.error as exc:
            if exc.winerror == 1168:  # not found
                return None
            raise
        return credential["CredentialBlob"].decode("utf-16")

    def _write(self, target: str, username: str, value: str) -> None:
        import win32cred

        win32cred.CredWrite({
            "Type": win32cred.CRED_TYPE_GENERIC,
            "TargetName": target,
            "UserName": username,
            "CredentialBlob": value,
            "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE,
        }, 0)

    def _delete(self, target: str) -> None:
        import pywintypes
        import win32cred

        try:
            win32cred.CredDelete(Type=win32cred.CRED_TYPE_GENERIC, TargetName=target)
        except pywintypes.error as exc:
            if exc.winerror != 1168:
                raise

    def get_password(self, service: str, username: str) -> str | None:
        count = self._read(self._target(service, username, "n"))
        if count is None:
            return None
        parts = [self._read(self._target(service, username, str(i))) for i in range(int(count))]
        return None if any(part is None for part in parts) else "".join(parts)  # type: ignore[arg-type]

    def set_password(self, service: str, username: str, password: str) -> None:
        self.delete_password(service, username)
        chunks = [password[i:i + _CHUNK_CHARS] for i in range(0, len(password), _CHUNK_CHARS)] or [""]
        for index, chunk in enumerate(chunks):
            self._write(self._target(service, username, str(index)), username, chunk)
        # The count is written last, so a half-written secret is never read back.
        self._write(self._target(service, username, "n"), username, str(len(chunks)))

    def delete_password(self, service: str, username: str) -> None:
        count = self._read(self._target(service, username, "n"))
        self._delete(self._target(service, username, "n"))
        for index in range(int(count or 0)):
            self._delete(self._target(service, username, str(index)))

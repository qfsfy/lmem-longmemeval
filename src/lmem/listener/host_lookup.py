"""Local rendezvous for reusing the selected assistant's live retrieval index."""

from __future__ import annotations

import atexit
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
import sys
import threading
import time

from .config import _shared_reference

_HOST = "127.0.0.1"
_AGENTS = {"claude-code", "codex"}
_MAX_REQUEST = 16000
_MAX_REPLY = 8000
_IO_TIMEOUT = 1.0


def _directory(root, agent):
    # Keep credentials in the user's own profile even when the memory store is shared.
    if sys.platform == "win32":
        cache = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        cache = Path.home() / "Library/Caches"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    identity = hashlib.sha256(os.fsencode(os.path.normcase(str(Path(root).resolve())))).hexdigest()
    return cache / "lmem" / "host-lookup" / f"{agent}-{identity[:32]}"


def _make_private(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Windows acquired mkdir(0700) support in Python 3.13. Older Pythons
    # need an explicit ACL at creation, before any credentials are published.
    if os.name == "nt" and sys.version_info < (3, 13):
        import ctypes
        from ctypes import wintypes

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("descriptor", ctypes.c_void_p),
                        ("inherit", wintypes.BOOL)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        desc = ctypes.c_void_p()
        # OWNER RIGHTS, with inheritance for new credential files.
        if not advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                "D:P(A;OICI;FA;;;OW)", 1, ctypes.byref(desc), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            attrs = SecurityAttributes(ctypes.sizeof(SecurityAttributes), desc, False)
            if not kernel.CreateDirectoryW(str(path), ctypes.byref(attrs)):
                error = ctypes.get_last_error()
                if error != 183:  # ERROR_ALREADY_EXISTS
                    raise ctypes.WinError(error)
        finally:
            kernel.LocalFree(desc)
    else:
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise PermissionError("invalid lookup credentials directory")
    if os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise PermissionError("lookup credentials directory is not private")


def _read(sock, size, deadline):
    data = bytearray()
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        sock.settimeout(remaining)
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError
        data.extend(chunk)
    return bytes(data)


def _frame(sock, limit, deadline):
    size, = struct.unpack("!I", _read(sock, 4, deadline))
    if not 0 < size <= limit:
        raise ValueError("invalid frame length")
    return _read(sock, size, deadline)


def _send(sock, data):
    sock.sendall(struct.pack("!I", len(data)) + data)


def _proof(key, role, challenge):
    return hmac.digest(key, role + challenge, "sha256")


class _LookupServer:
    def __init__(self, root, agent, fn, directory, binding):
        self.root, self.agent, self.fn = root, agent, fn
        self.binding = binding
        self.key = secrets.token_bytes(32)
        self.stop = threading.Event()
        self.busy = threading.Lock()
        self.address_file = directory / f"{time.time_ns():020d}-{os.getpid()}-{secrets.token_hex(8)}.json"
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.sock.bind((_HOST, 0))
            self.sock.listen(4)
            self.sock.settimeout(0.20)
            port = self.sock.getsockname()[1]
            # Unique, exclusively created file owned by this instance. A reader
            # concurrent with publication can skip an incomplete descriptor.
            with os.fdopen(os.open(self.address_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                           "w", encoding="ascii") as out:
                json.dump([port, self.key.hex()], out)
            self.thread = threading.Thread(target=self._serve, name="lmem-host-lookup", daemon=True)
            self.thread.start()
            atexit.register(self.close)
        except BaseException:
            self.sock.close()
            self.address_file.unlink(missing_ok=True)
            raise

    def _allowed(self):
        from .recall import _permitted
        return (not self.stop.is_set() and _permitted(self.root, self.agent)
                and self.binding == _shared_reference(self.root / "config.json"))

    def _serve(self):
        while not self.stop.is_set():
            try:
                client, _ = self.sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            if self.stop.is_set() or not self.busy.acquire(blocking=False):
                client.close()
                continue
            threading.Thread(target=self._handle, args=(client,), daemon=True,
                             name="lmem-host-query").start()

    def _handle(self, client):
        try:
            with client:
                deadline = time.monotonic() + _IO_TIMEOUT
                challenge = _read(client, 32, deadline)
                nonce = secrets.token_bytes(32)
                identity = challenge + nonce
                client.sendall(nonce + _proof(self.key, b"server", identity))
                if not hmac.compare_digest(_read(client, 32, deadline), _proof(self.key, b"client", identity)):
                    return
                prompt = _frame(client, _MAX_REQUEST, deadline).decode("utf-8")
                if not prompt.strip() or len(prompt) > 4000 or not self._allowed():
                    return
                cards = self.fn(prompt)
                if not isinstance(cards, list) or not self._allowed():
                    return
                facts = [text[:400] for text in cards[:3] if isinstance(text, str) and text.strip()]
                result = json.dumps(facts, ensure_ascii=False).encode("utf-8")
                if len(result) <= _MAX_REPLY:
                    _send(client, result)
        except Exception:
            # A failed warm lookup falls back in the hook. No body or prompt is logged.
            pass
        finally:
            self.busy.release()

    def close(self):
        atexit.unregister(self.close)
        self.stop.set()
        self.sock.close()
        try:
            self.address_file.unlink(missing_ok=True)
        finally:
            self.thread.join(timeout=1)


def start_lookup(root, agent, fn):
    """Return a closeable handle, or None when this host or store cannot serve."""
    if agent not in _AGENTS:
        return None
    root = Path(root).resolve()
    try:
        binding = _shared_reference(root / "config.json")
        if not binding or not binding.get("space") or not binding.get("store_path"):
            return None
        directory = _directory(root, agent)
        _make_private(directory)
        return _LookupServer(root, agent, fn, directory, binding)
    except (OSError, ValueError, RuntimeError):
        return None


def try_lookup(root, agent, prompt, timeout=2.0):
    """Return a verified response (including []), or None for caller fallback."""
    if agent not in _AGENTS or not isinstance(prompt, str) or not prompt.strip():
        return None
    deadline = time.monotonic() + timeout
    try:
        data = prompt[:4000].encode("utf-8")
        directory = _directory(root, agent)
        # Time-stamped instance names let another process close/remove its file
        # concurrently without a stat race dropping the whole list of servers.
        candidates = sorted(directory.glob("*.json"), reverse=True)
    except (OSError, ValueError):
        return None
    for path in candidates:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            with path.open("rb") as fh:
                port, token = json.loads(fh.read(256))
            key = bytes.fromhex(token)
            if len(key) != 32 or type(port) is not int or not 0 < port < 65536:
                continue
            try:
                client = socket.create_connection((_HOST, port), timeout=min(.20, remaining))
            except ConnectionRefusedError:
                path.unlink(missing_ok=True)
                continue
            with client:
                challenge = secrets.token_bytes(32)
                client.sendall(challenge)
                reply = _read(client, 64, min(deadline, time.monotonic() + .30))
                identity = challenge + reply[:32]
                if not hmac.compare_digest(reply[32:], _proof(key, b"server", identity)):
                    continue
                client.sendall(_proof(key, b"client", identity))
                _send(client, data)
                cards = json.loads(_frame(client, _MAX_REPLY, deadline))
                if isinstance(cards, list) and all(isinstance(card, str) for card in cards):
                    return cards
        except (OSError, ValueError, TypeError):
            continue
    return None

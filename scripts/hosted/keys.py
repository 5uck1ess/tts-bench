"""API keys for the hosted collector.

Source of truth is a 1Password item named by TTS_BENCH_OP_ITEM (an item name, or an
`op://<vault>/<item>` reference); TTS_BENCH_OP_VAULT and TTS_BENCH_OP_ACCOUNT are optional and are
passed to `op` only when set. Each new `op` process may ask for approval, so the first run fetches
every field once and caches it DPAPI-encrypted to the Windows account
(%LOCALAPPDATA%/tts-bench/hosted_keys.dpapi, 12 h TTL). Later runs read the cache and never touch
1Password. Keys are never printed, logged or written in plaintext; sidecars carry an 8-char
sha256 fingerprint at most. `--refresh-keys` (or deleting the file) forces a new fetch.
"""

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ENV_ITEM, ENV_VAULT, ENV_ACCOUNT = "TTS_BENCH_OP_ITEM", "TTS_BENCH_OP_VAULT", "TTS_BENCH_OP_ACCOUNT"
CACHE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "tts-bench" / "hosted_keys.dpapi"
TTL_S = 12 * 3600

# provider slug -> field label in the item, where the label differs from the slug.
FIELD = {"soniox": "sonioux", "openrouter": "minimaxOPENROUTER", "boson": "higgs",
         "neuphonic": "neutts"}

_cache = None


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data, protect):
    src = _Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)),
                                       ctypes.POINTER(ctypes.c_char)))
    dst = _Blob()
    fn = ctypes.windll.crypt32.CryptProtectData if protect else ctypes.windll.crypt32.CryptUnprotectData
    if not fn(ctypes.byref(src), None, None, None, None, 0, ctypes.byref(dst)):
        raise OSError("DPAPI call failed")
    try:
        return ctypes.string_at(dst.pbData, dst.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(dst.pbData)


def _op_location(env=None):
    """(item, vault, account) from the environment; vault and account are "" when unset."""
    env = os.environ if env is None else env
    item = env.get(ENV_ITEM, "").strip()
    vault = env.get(ENV_VAULT, "").strip()
    account = env.get(ENV_ACCOUNT, "").strip()
    if not item:
        raise SystemExit(
            f"set {ENV_ITEM} to the 1Password item that holds the hosted API keys (its name, or "
            f"op://<vault>/<item>); optionally {ENV_VAULT} and {ENV_ACCOUNT}")
    if item.startswith("op://"):
        parts = item[len("op://"):].split("/")
        if len(parts) != 2 or not all(p.strip() for p in parts):
            raise SystemExit(f"{ENV_ITEM} must be an item name or op://<vault>/<item>")
        vault, item = parts[0].strip(), parts[1].strip()
    return item, vault, account


def _op_cmd(env=None):
    item, vault, account = _op_location(env)
    cmd = ["op", "item", "get", item, "--format", "json"]
    if vault:
        cmd += ["--vault", vault]
    if account:
        cmd += ["--account", account]
    return cmd


def _fetch_op():
    out = subprocess.run(_op_cmd(), capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise SystemExit(f"op item get failed: {out.stderr.strip()[:300]}")
    fields = json.loads(out.stdout)["fields"]
    return {f["label"]: f["value"] for f in fields if f.get("label") and f.get("value")}


def _load(refresh=False, stale_ok=False):
    global _cache
    if _cache is not None and not refresh:
        return _cache
    if stale_ok:  # unattended runs (speed_sample): any cache age, never prompt via op
        if not CACHE.exists():
            raise SystemExit("no key cache; run --refresh-keys interactively first")
        _cache = json.loads(_dpapi(CACHE.read_bytes(), protect=False))
        return _cache
    if not refresh and CACHE.exists() and time.time() - CACHE.stat().st_mtime < TTL_S:
        try:
            _cache = json.loads(_dpapi(CACHE.read_bytes(), protect=False))
            return _cache
        except (OSError, ValueError):
            pass
    _cache = _fetch_op()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(_dpapi(json.dumps(_cache).encode(), protect=True))
    return _cache


def refresh():
    _load(refresh=True)


class MissingKey(SystemExit):
    """The cache/1Password item has no field for this provider. A SystemExit, so one-off runs still
    stop with the message; the unattended sampler catches it and skips just that vendor (a cache
    made before a vendor was added must not fail the whole pass)."""


def get(provider, stale_ok=False):
    label = FIELD.get(provider, provider)
    key = _load(stale_ok=stale_ok).get(label)
    if not key:
        raise MissingKey(f"no '{label}' field in the 1Password item named by {ENV_ITEM}")
    return key.strip()


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()[:8]

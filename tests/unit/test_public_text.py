"""Shipped repository files carry no internal addresses, paths, or secrets.

Every tracked non-lockfile in the repository is checked with structural rules
(no internal literals need to be embedded here):
  - no IPv4 addresses outside loopback, wildcard, RFC 5737, and documented
    example cluster addresses;
  - no local home, root, or mount filesystem paths;
  - no unrecognized remote URLs or SCP-style SSH repository endpoints;
  - no PEM private keys or common credential token formats.
"""

from __future__ import annotations

import ipaddress
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).parents[2]
SKIP_FILES = frozenset({"uv.lock", "engine/uv.lock"})

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])/(?:home|Users|root|mnt)/[A-Za-z0-9_.-]+"
)
_URL_RE = re.compile(
    r"(?:https?|ssh|git|redis|mooncakestore)://[^\s\"'<>`)\]]+"
)
_SCP_GIT_RE = re.compile(r"\bgit@[A-Za-z0-9.-]+:[A-Za-z0-9_./-]+")
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE" + r" KEY-----")
_TOKEN_RE = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}|LTAI[0-9A-Za-z]{12,})\b"
)

_ALLOWED_IPV4_GLOBAL = frozenset({"127.0.0.1", "0.0.0.0"})
_ALLOWED_IPV4_PER_FILE = {
    "artifact/cluster/cluster.example.env": frozenset(
        f"10.0.0.{octet}" for octet in range(10, 14)
    ),
}
_DOC_NETS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
)
_ALLOWED_URL_HOSTS = frozenset({
    "127.0.0.1",
    "localhost",
    "host",
    "example.org",
    "github.com",
    "huggingface.co",
    "docs.astral.sh",
    "www.apache.org",
})
_ALLOWED_TEST_MOCK_HOSTS = frozenset({"e", "e0", "e1", "scheduler"})


def _shipped_files() -> list[tuple[str, Path]]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        rel_paths = [p for p in out.stdout.split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        rel_paths = [
            str(p.relative_to(ROOT))
            for p in ROOT.rglob("*")
            if p.is_file()
            and not any(
                part in (
                    ".git",
                    ".venv",
                    "__pycache__",
                    ".pytest_cache",
                    ".ruff_cache",
                    "outputs",
                    "results",
                    "dist",
                    "build",
                )
                for part in p.parts
            )
        ]
    files = []
    for rel in rel_paths:
        if rel in SKIP_FILES:
            continue
        path = ROOT / rel
        if path.is_file():
            files.append((rel, path))
    return files


def _is_allowed_ipv4(rel: str, addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return True  # not a valid IPv4 (e.g. a version-like string)
    if addr in _ALLOWED_IPV4_GLOBAL:
        return True
    if addr in _ALLOWED_IPV4_PER_FILE.get(rel, ()):
        return True
    return any(ip in net for net in _DOC_NETS)


def _is_allowed_url(rel: str, raw_url: str) -> bool:
    # Template strings with shell/python/doc placeholders (e.g. http://$ip:...,
    # http://{env[...]}, redis://host:port/0) are not literal hostnames.
    authority = raw_url.split("://", 1)[1].split("/", 1)[0]
    if any(ch in authority for ch in ("$", "{", "}", "<", ">")):
        return True
    parsed = urlparse(raw_url)
    host = (parsed.hostname or "").lower()
    if host in _ALLOWED_URL_HOSTS:
        return True
    return rel.startswith("tests/") and host in _ALLOWED_TEST_MOCK_HOSTS


def test_no_non_example_ipv4_addresses():
    files = _shipped_files()
    assert files
    violations = []
    for rel, path in files:
        text = path.read_text(errors="ignore")
        for match in _IPV4_RE.finditer(text):
            addr = match.group(0)
            if not _is_allowed_ipv4(rel, addr):
                violations.append((rel, addr))
    assert not violations, f"unexpected IPv4 addresses: {violations}"


def test_no_local_home_or_mount_paths():
    files = _shipped_files()
    assert files
    violations = []
    for rel, path in files:
        text = path.read_text(errors="ignore")
        for match in _LOCAL_PATH_RE.finditer(text):
            violations.append((rel, match.group(0)))
    assert not violations, f"local filesystem paths in tracked files: {violations}"


def test_no_unrecognized_remote_urls():
    files = _shipped_files()
    assert files
    violations = []
    for rel, path in files:
        text = path.read_text(errors="ignore")
        for match in _URL_RE.finditer(text):
            url = match.group(0).rstrip(".,;:")
            if not _is_allowed_url(rel, url):
                violations.append((rel, url))
        for match in _SCP_GIT_RE.finditer(text):
            violations.append((rel, match.group(0)))
    assert not violations, f"unrecognized remote URLs: {violations}"


def test_no_private_keys_or_credential_tokens():
    files = _shipped_files()
    assert files
    violations = []
    for rel, path in files:
        text = path.read_text(errors="ignore")
        if _PRIVATE_KEY_RE.search(text):
            violations.append((rel, "private-key-header"))
        for match in _TOKEN_RE.finditer(text):
            violations.append((rel, match.group(0)[:8] + "..."))
    assert not violations, f"credential-like material found: {violations}"


def test_no_shipped_trace_meta_files():
    meta_dir = ROOT / "artifact" / "traces" / "meta"
    assert not meta_dir.exists(), "artifact/traces/meta should not exist"
    leaked = [
        rel for rel, _ in _shipped_files()
        if rel.endswith(".meta.json") or rel.startswith("artifact/traces/meta/")
    ]
    assert not leaked, f"unexpected trace metadata files: {leaked}"


def test_gitignore_omits_internal_doc_paths():
    lines = [
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    leaked = [
        line for line in lines
        if line.startswith(("/docs/", "docs/"))
        or line.endswith((".md", ".json"))
    ]
    assert not leaked, f"internal doc paths in .gitignore: {leaked}"

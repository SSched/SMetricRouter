#!/usr/bin/env python3
"""Materialize and verify the artifact trace rungs from the bundled .xz archives.

The repository ships only the largest rung of each workload family, compressed
with xz:

  - agent_traceA_1800s_r16.jsonl.xz          (production agent trace)
  - codex_sharegpt_trace_1800s_n590.jsonl.xz (Codex SWE-Bench-Pro)

Both workload ladders are strictly nested by design:
  - Production rungs are prefixes of r16 ordered by
    ``_stable_unit(seed, session_id, "thin")`` (see ``ssched.trace.sampler``).
  - Codex rungs are prefixes of n590 ordered by
    ``_stable_unit(seed, trial_index, "admit")`` (see ``ssched.trace.codex_sharegpt``).

Using the session counts below (seed 42), this script reconstructs every rung
in ``SHA256SUMS`` byte-for-byte with Python's standard library only (no
third-party dependencies and no network access).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PROD_BASE_NAME = "agent_traceA_1800s_r16.jsonl"
CODEX_BASE_NAME = "codex_sharegpt_trace_1800s_n590.jsonl"
SAMPLING_SEED = 42
_CODEX_SID_RE = re.compile(r"^codex(\d+)$")

# Exact session prefix lengths for every rung in SHA256SUMS.
RUNG_SESSIONS: dict[str, int] = {
    "codex_sharegpt_trace_1800s_n320.jsonl": 320,
    "codex_sharegpt_trace_1800s_n380.jsonl": 380,
    "codex_sharegpt_trace_1800s_n440.jsonl": 440,
    "codex_sharegpt_trace_1800s_n470.jsonl": 470,
    "codex_sharegpt_trace_1800s_n500.jsonl": 500,
    "codex_sharegpt_trace_1800s_n530.jsonl": 530,
    "codex_sharegpt_trace_1800s_n560.jsonl": 560,
    "codex_sharegpt_trace_1800s_n590.jsonl": 590,
    "agent_traceA_1800s_r0p75.jsonl": 286,
    "agent_traceA_1800s_r1.jsonl": 381,
    "agent_traceA_1800s_r1p5.jsonl": 585,
    "agent_traceA_1800s_r1p75.jsonl": 710,
    "agent_traceA_1800s_r2.jsonl": 803,
    "agent_traceA_1800s_r2p25.jsonl": 894,
    "agent_traceA_1800s_r2p5.jsonl": 990,
    "agent_traceA_1800s_r2p75.jsonl": 1108,
    "agent_traceA_1800s_r6.jsonl": 2359,
    "agent_traceA_1800s_r7.jsonl": 2728,
    "agent_traceA_1800s_r8.jsonl": 3137,
    "agent_traceA_1800s_r9.jsonl": 3524,
    "agent_traceA_1800s_r10.jsonl": 3914,
    "agent_traceA_1800s_r11.jsonl": 4300,
    "agent_traceA_1800s_r12.jsonl": 4672,
    "agent_traceA_1800s_r13.jsonl": 5068,
    "agent_traceA_1800s_r14.jsonl": 5480,
    "agent_traceA_1800s_r15.jsonl": 5864,
    "agent_traceA_1800s_r16.jsonl": 6271,
}


@dataclass(frozen=True)
class RungSpec:
    name: str
    family: str  # "production" | "codex"
    seed: int
    sessions: int


@dataclass
class LoadedBase:
    lines: list[bytes]
    line_sids: list[str]
    unique_sids: list[str]


def _stable_unit(seed: int, key: str | int, salt: str) -> float:
    """Match the deterministic per-session draw in ssched.trace."""
    digest = hashlib.sha256(f"{seed}:{salt}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _parse_codex_trial(session_id: str) -> int:
    match = _CODEX_SID_RE.fullmatch(session_id)
    if match is None:
        raise ValueError(f"unexpected Codex session_id: {session_id!r}")
    return int(match.group(1))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(source_dir: Path = SCRIPT_DIR) -> dict[str, str]:
    sums_path = source_dir / "SHA256SUMS"
    checksums: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split()
        checksums[name] = digest
    return checksums


def resolve_target_name(spec: str, checksums: dict[str, str]) -> str:
    if spec in checksums:
        return spec
    candidates = (
        f"codex_sharegpt_trace_1800s_{spec}.jsonl"
        if spec.startswith("n")
        else f"agent_traceA_1800s_{spec}.jsonl",
    )
    for candidate in candidates:
        if candidate in checksums:
            return candidate
    raise ValueError(f"unknown trace rung {spec!r}; see SHA256SUMS")


def load_rung_spec(name: str) -> RungSpec:
    if name not in RUNG_SESSIONS:
        raise ValueError(f"missing session count for trace rung {name!r}")
    sessions = RUNG_SESSIONS[name]
    if name.startswith("agent_traceA_"):
        return RungSpec(name=name, family="production", seed=SAMPLING_SEED, sessions=sessions)
    if name.startswith("codex_sharegpt_trace_"):
        return RungSpec(name=name, family="codex", seed=SAMPLING_SEED, sessions=sessions)
    raise ValueError(f"unrecognized trace family for {name!r}")


def _base_name_for(family: str) -> str:
    if family == "production":
        return PROD_BASE_NAME
    if family == "codex":
        return CODEX_BASE_NAME
    raise ValueError(f"unknown family: {family!r}")


def _load_base(
    family: str,
    checksums: dict[str, str],
    source_dir: Path,
) -> LoadedBase:
    base_name = _base_name_for(family)
    archive = source_dir / f"{base_name}.xz"
    if not archive.is_file():
        raise FileNotFoundError(f"missing bundled trace archive: {archive}")
    raw = lzma.decompress(archive.read_bytes())
    actual = hashlib.sha256(raw).hexdigest()
    expected = checksums[base_name]
    if actual != expected:
        raise RuntimeError(
            f"bundled archive {archive.name} decompressed to sha256 {actual}, "
            f"expected {expected}"
        )
    lines = raw.splitlines(keepends=True)
    line_sids: list[str] = []
    seen: set[str] = set()
    unique_sids: list[str] = []
    for line in lines:
        sid = str(json.loads(line)["session_id"])
        line_sids.append(sid)
        if sid not in seen:
            seen.add(sid)
            unique_sids.append(sid)
    return LoadedBase(lines=lines, line_sids=line_sids, unique_sids=unique_sids)


def _rank_sessions(unique_sids: list[str], family: str, seed: int) -> list[str]:
    if family == "production":
        return sorted(unique_sids, key=lambda sid: _stable_unit(seed, sid, "thin"))
    if family == "codex":
        return sorted(
            unique_sids,
            key=lambda sid: _stable_unit(seed, _parse_codex_trial(sid), "admit"),
        )
    raise ValueError(f"unknown family: {family!r}")


def _write_verified_subset(
    base: LoadedBase,
    selected_sids: set[str],
    dst: Path,
    expected_sha256: str,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    keep_all = len(selected_sids) == len(base.unique_sids)
    digest = hashlib.sha256()
    try:
        with tmp.open("wb") as fh:
            if keep_all:
                for line in base.lines:
                    fh.write(line)
                    digest.update(line)
            else:
                for line, sid in zip(base.lines, base.line_sids):
                    if sid in selected_sids:
                        fh.write(line)
                        digest.update(line)
        actual = digest.hexdigest()
        if actual != expected_sha256:
            raise RuntimeError(
                f"reconstructed {dst.name} has sha256 {actual}, "
                f"expected {expected_sha256}"
            )
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def materialize_traces(
    output_dir: Path = SCRIPT_DIR,
    targets: Sequence[str] | None = None,
    *,
    force: bool = False,
    verify_only: bool = False,
    source_dir: Path = SCRIPT_DIR,
    quiet: bool = False,
) -> tuple[list[Path], int, int]:
    """Unpack and sample requested trace rungs into ``output_dir``.

    Returns ``(paths, materialized_count, cached_count)``.
    """
    checksums = load_checksums(source_dir)
    if targets:
        names = list(dict.fromkeys(resolve_target_name(t, checksums) for t in targets))
    else:
        names = list(checksums.keys())

    output_dir = Path(output_dir)
    specs = [load_rung_spec(name) for name in names]

    if verify_only:
        paths: list[Path] = []
        for spec in specs:
            dst = output_dir / spec.name
            if not dst.is_file():
                raise FileNotFoundError(f"missing trace: {dst}")
            actual = sha256_file(dst)
            expected = checksums[spec.name]
            if actual != expected:
                raise RuntimeError(
                    f"sha256 mismatch for {dst}: got {actual}, expected {expected}"
                )
            paths.append(dst)
        if not quiet:
            print(f"ok: verified {len(paths)} trace(s) in {output_dir}")
        return paths, 0, len(paths)

    pending: list[RungSpec] = []
    cached = 0
    for spec in specs:
        dst = output_dir / spec.name
        if not force and dst.is_file():
            actual = sha256_file(dst)
            if actual == checksums[spec.name]:
                cached += 1
                continue
            raise RuntimeError(
                f"existing trace {dst} has unexpected sha256 {actual} "
                f"(expected {checksums[spec.name]}); pass --force to replace"
            )
        pending.append(spec)

    loaded_bases: dict[str, LoadedBase] = {}
    ranked_cache: dict[tuple[str, int], list[str]] = {}
    materialized = 0

    for spec in pending:
        base = loaded_bases.get(spec.family)
        if base is None:
            if not quiet:
                print(
                    f"unpacking {_base_name_for(spec.family)}.xz ...",
                    flush=True,
                )
            base = _load_base(spec.family, checksums, source_dir)
            loaded_bases[spec.family] = base

        ranked = ranked_cache.get((spec.family, spec.seed))
        if ranked is None:
            ranked = _rank_sessions(base.unique_sids, spec.family, spec.seed)
            ranked_cache[(spec.family, spec.seed)] = ranked

        if spec.sessions > len(ranked):
            raise RuntimeError(
                f"{spec.name} requires {spec.sessions} sessions, but base "
                f"archive only has {len(ranked)}"
            )

        selected = set(ranked[: spec.sessions])
        dst = output_dir / spec.name
        _write_verified_subset(base, selected, dst, checksums[spec.name])
        materialized += 1
        if not quiet:
            print(f"  wrote {spec.name} ({spec.sessions} sessions)", flush=True)

    paths = [output_dir / spec.name for spec in specs]
    if not quiet:
        print(
            f"ok: {len(paths)} trace(s) ready in {output_dir} "
            f"({materialized} materialized, {cached} cached)"
        )
    return paths, materialized, cached


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "rungs",
        nargs="*",
        help="optional rung labels (e.g. r9 n470) or filenames to materialize; "
        "omit to materialize all rungs listed in SHA256SUMS",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR,
        help=f"destination directory (default: {SCRIPT_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing files even if their checksum differs",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify existing files against SHA256SUMS without writing",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress progress output",
    )
    args = parser.parse_args(argv)
    try:
        materialize_traces(
            output_dir=args.output_dir,
            targets=args.rungs or None,
            force=args.force,
            verify_only=args.verify_only,
            quiet=args.quiet,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

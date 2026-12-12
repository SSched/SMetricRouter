"""RunManifest contract: save/load, hashing, git commit helper."""

from pathlib import Path

import pytest

from ssched.manifest import RunManifest, current_git_commit, sha256_of

MINI_TRACE = Path(__file__).parent.parent / "data" / "mini_trace.jsonl"


def make_manifest() -> RunManifest:
    return RunManifest(
        run_id="smoke_20260703_0001",
        policy="smetric",
        model="Qwen3-Coder-30B-A3B-Instruct",
        trace_path=str(MINI_TRACE),
        trace_sha256=sha256_of(MINI_TRACE),
        git_commit="deadbeef",
        config={"dispatch_mode": "thinktime", "seed": 42},
        instances=[
            {"engine_id": "engine_0", "host": "gpu-host", "gpu_ids": [0],
             "tp": 1, "endpoint": "http://localhost:8000"},
        ],
        vllm_version="0.18.1",
        vllm_patches=["0001-fix-kv-transfer-abort-race.patch"],
        scheduler_args={"policy": "smetric", "engine_state_period_ms": 50},
        started_at_unix=1700000000.0,
    )


def test_save_load_round_trip(tmp_path):
    manifest = make_manifest()
    path = tmp_path / "run" / "manifest.json"
    manifest.save(path)
    assert RunManifest.load(path) == manifest


def test_version_mismatch_rejected(tmp_path):
    path = tmp_path / "manifest.json"
    make_manifest().save(path)
    text = path.read_text().replace('"manifest_version": 1',
                                    '"manifest_version": 99')
    path.write_text(text)
    with pytest.raises(ValueError):
        RunManifest.load(path)


def test_sha256_is_stable():
    assert sha256_of(MINI_TRACE) == sha256_of(MINI_TRACE)
    assert len(sha256_of(MINI_TRACE)) == 64


def test_current_git_commit(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True,
                       capture_output=True,
                       env={"PATH": "/usr/bin:/bin",
                            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})

    git("init", "-b", "main")
    (tmp_path / "f").write_text("x")
    git("add", "f")
    git("commit", "-m", "init")

    commit = current_git_commit(tmp_path)
    assert len(commit) == 40 and "-dirty" not in commit

    (tmp_path / "f").write_text("changed")
    assert current_git_commit(tmp_path).endswith("-dirty")

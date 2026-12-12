"""Patch CLI state expectations and patch-native manifest inputs."""

import pytest

from ssched.instances import patcher
from ssched.instances.refresh_manifest import patch_targets


def test_check_defaults_to_applied(monkeypatch, tmp_path):
    monkeypatch.setattr(
        patcher, "check", lambda _: {"state": "pristine"})
    with pytest.raises(SystemExit, match="expected 'applied'"):
        patcher.main(["check", "--venv", str(tmp_path)])


def test_check_can_expect_pristine(monkeypatch, tmp_path):
    monkeypatch.setattr(
        patcher, "check", lambda _: {"state": "pristine"})
    patcher.main([
        "check", "--venv", str(tmp_path), "--expect", "pristine"])


def test_patch_targets_match_manifest():
    series = patcher.series_dir("0.18.1")
    targets = {
        target
        for path in series.glob("*.patch")
        for target in patch_targets(path)
    }
    manifest = patcher.load_manifest("0.18.1")
    assert targets == set(manifest["files"])

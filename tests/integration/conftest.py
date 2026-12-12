"""Integration fixtures: a real Redis (binary or docker) + mock engines."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
import uuid

import pytest
import redis as redis_lib
import uvicorn

from ssched.state.store import EngineStateStore
from ssched.testing.mock_engine import MockEngine


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="session")
def redis_url():
    port = free_port()
    binary = os.environ.get("SSCHED_REDIS_SERVER") or shutil.which("redis-server")
    proc = None
    container = None

    if binary:
        proc = subprocess.Popen(
            [binary, "--port", str(port), "--save", "", "--appendonly", "no"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif shutil.which("docker"):
        container = f"ssched-test-redis-{uuid.uuid4().hex[:8]}"
        try:
            subprocess.run(
                ["docker", "run", "-d", "--rm", "--name", container,
                 "-p", f"127.0.0.1:{port}:6379", "redis:7-alpine"],
                check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = (exc.stderr.decode(errors="ignore").strip()
                      if isinstance(exc, subprocess.CalledProcessError)
                      and exc.stderr else str(exc))
            pytest.skip(
                "redis-server not found and docker cannot start redis:7-alpine "
                f"({detail.splitlines()[-1] if detail else 'unavailable'}; "
                "install redis-server or set SSCHED_REDIS_SERVER)")
    else:
        pytest.skip("no redis-server binary or docker available "
                    "(set SSCHED_REDIS_SERVER)")

    url = f"redis://127.0.0.1:{port}/0"
    client = redis_lib.Redis.from_url(url)
    deadline = time.time() + 30
    while True:
        try:
            if client.ping():
                break
        except redis_lib.RedisError:
            pass
        if time.time() > deadline:
            pytest.fail("redis did not come up within 30s")
        time.sleep(0.1)
    client.close()

    yield url

    if proc is not None:
        proc.terminate()
        proc.wait(timeout=10)
    if container is not None:
        subprocess.run(["docker", "stop", container], capture_output=True)


@pytest.fixture
def state_store(redis_url):
    store = EngineStateStore(redis_url)
    store.clear()
    yield store
    store.clear()
    store.close()


@pytest.fixture
def run_engine():
    """Start MockEngine apps under uvicorn threads; returns (engine)->url."""
    running: list[tuple[uvicorn.Server, threading.Thread, MockEngine]] = []

    def _run(engine: MockEngine) -> str:
        port = free_port()
        config = uvicorn.Config(engine.app, host="127.0.0.1", port=port,
                                log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 15
        while not server.started:
            if time.time() > deadline:
                pytest.fail("mock engine did not start within 15s")
            time.sleep(0.01)
        running.append((server, thread, engine))
        return f"http://127.0.0.1:{port}"

    yield _run

    for server, thread, engine in running:
        server.should_exit = True
        thread.join(timeout=5)
        engine.shutdown()

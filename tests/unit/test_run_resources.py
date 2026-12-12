import resource

from ssched import run


def test_ensure_nofile_raises_soft_limit(monkeypatch):
    limits = iter([(1024, 1_048_576), (65_536, 1_048_576)])
    calls = []
    monkeypatch.setattr(resource, "getrlimit", lambda _: next(limits))
    monkeypatch.setattr(resource, "setrlimit",
                        lambda which, value: calls.append((which, value)))

    assert run._ensure_nofile() == (65_536, 1_048_576)
    assert calls == [(resource.RLIMIT_NOFILE, (65_536, 1_048_576))]

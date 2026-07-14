"""Regression coverage for Honcho hybrid/background teardown."""

from types import SimpleNamespace
import threading

from plugins.memory.honcho import client as honcho_client
from plugins.memory.honcho.session import HonchoSessionManager


class _Closable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _manager_config():
    return SimpleNamespace(
        write_frequency="turn",
        dialectic_reasoning_level="low",
        dialectic_dynamic=True,
        dialectic_max_chars=600,
        observation_mode="directional",
        user_observe_me=True,
        user_observe_others=True,
        ai_observe_me=True,
        ai_observe_others=True,
        message_max_chars=25000,
        dialectic_max_input_chars=10000,
    )


def test_close_honcho_client_closes_cached_http_transports_and_resets_slot():
    honcho_client.reset_honcho_client()
    sync_transport = _Closable()
    async_transport = _Closable()
    fake_client = SimpleNamespace(_http=sync_transport, _async_http=async_transport)

    cached = honcho_client._honcho_client_slot.get(lambda: fake_client)
    assert cached is fake_client

    honcho_client.close_honcho_client()

    assert sync_transport.closed is True
    assert async_transport.closed is True
    assert honcho_client._honcho_client_slot.peek() is None


def test_context_prefetch_threads_are_tracked_and_joined(monkeypatch):
    mgr = HonchoSessionManager(honcho=None, config=_manager_config())
    started = threading.Event()
    release = threading.Event()

    def fake_get_prefetch_context(session_key, user_message=None):
        started.set()
        assert session_key == "session-1"
        assert user_message == "hello"
        release.wait(timeout=2)
        return {"representation": "context"}

    monkeypatch.setattr(mgr, "get_prefetch_context", fake_get_prefetch_context)

    mgr.prefetch_context("session-1", "hello")
    assert started.wait(timeout=2)
    assert len(mgr._context_threads) == 1
    tracked_thread = mgr._context_threads[0]
    assert tracked_thread.name == "honcho-context-prefetch"
    assert tracked_thread.is_alive()

    release.set()
    mgr.shutdown()

    assert mgr._shutdown_requested is True
    assert mgr._context_threads == []
    assert not tracked_thread.is_alive()
    assert mgr.pop_context_result("session-1") == {}


def test_prefetch_is_ignored_after_shutdown_requested(monkeypatch):
    mgr = HonchoSessionManager(honcho=None, config=_manager_config())
    mgr._shutdown_requested = True
    called = False

    def fake_get_prefetch_context(*_args, **_kwargs):
        nonlocal called
        called = True
        return {"representation": "context"}

    monkeypatch.setattr(mgr, "get_prefetch_context", fake_get_prefetch_context)

    mgr.prefetch_context("session-1", "hello")

    assert called is False
    assert mgr._context_threads == []

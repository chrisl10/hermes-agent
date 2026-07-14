"""Regression coverage for AIAgent.close memory-provider teardown."""

import threading
from unittest.mock import MagicMock, patch

from run_agent import AIAgent


def test_close_shuts_down_memory_provider_once_before_resource_cleanup():
    agent = AIAgent.__new__(AIAgent)
    setattr(agent, "session_id", "close-memory-test")
    setattr(agent, "_active_children_lock", threading.Lock())
    setattr(agent, "_active_children", [])
    setattr(agent, "client", None)
    shutdown_memory_provider = MagicMock()
    setattr(agent, "shutdown_memory_provider", shutdown_memory_provider)

    cleanup_order = []

    with (
        patch("tools.process_registry.process_registry.kill_all", side_effect=lambda **_: cleanup_order.append("processes")),
        patch("run_agent.cleanup_vm", side_effect=lambda *_: cleanup_order.append("terminal")),
        patch("run_agent.cleanup_browser", side_effect=lambda *_: cleanup_order.append("browser")),
    ):
        agent.close()
        agent.close()

    shutdown_memory_provider.assert_called_once_with([])
    assert cleanup_order[:3] == ["processes", "terminal", "browser"]
    assert getattr(agent, "_memory_provider_shutdown_done") is True

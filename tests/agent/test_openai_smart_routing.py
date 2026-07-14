from types import SimpleNamespace
from unittest.mock import patch

from agent.openai_smart_routing import (
    classify_route,
    clear_codex_reasoning_on_route_change,
    effective_model_display,
    effective_routed_model,
    latest_user_message,
    record_routed_model_usage,
    resolve_openai_smart_route,
)


def _agent(model="gpt-5.6-sol"):
    return SimpleNamespace(
        model=model,
        provider="openai-codex",
        reasoning_config={"enabled": True, "effort": "high"},
    )


def _enabled_cfg(*, default_route="sol", downgrade_after_turns=2):
    return {
        "openai_smart_routing": {
            "enabled": True,
            "default_route": default_route,
            "stickiness": {
                "enabled": True,
                "downgrade_after_turns": downgrade_after_turns,
                "clear_reasoning_on_model_switch": True,
            },
            "routes": {
                "sol": {"model": "gpt-5.6-sol", "reasoning_effort": "high"},
                "terra": {"model": "gpt-5.6-terra", "reasoning_effort": "medium"},
                "luna": {"model": "gpt-5.6-luna", "reasoning_effort": "none"},
            },
        }
    }


def test_latest_user_message_ignores_system_and_tool_noise():
    messages = [
        {"role": "system", "content": "debug infra migration"},
        {"role": "user", "content": "summarize this"},
        {"role": "tool", "content": "stack trace"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "format this as bullets"},
    ]
    assert latest_user_message(messages) == "format this as bullets"


def test_latest_user_message_excludes_honcho_injected_memory_context():
    messages = [
        {
            "role": "user",
            "content": (
                "Summarize this in one word.\n\n"
                "<memory-context>\n"
                "Remember prior production gateway deployment and debugging work.\n"
                "</memory-context>"
            ),
        }
    ]

    latest = latest_user_message(messages)

    assert latest == "Summarize this in one word."
    assert classify_route(latest, default_route="sol") == (
        "luna",
        "short_easy_keyword",
    )


def test_classifier_routes_easy_balanced_and_hard():
    assert classify_route("summarize this briefly", default_route="sol")[0] == "luna"
    assert classify_route("explain this routine update", default_route="sol")[0] == "terra"
    assert classify_route("debug the production OAuth gateway regression", default_route="sol")[0] == "sol"
    assert classify_route("continue", default_route="sol")[0] == "sol"


def test_same_user_turn_is_pinned_across_tool_loop():
    agent = _agent()
    messages = [{"role": "user", "content": "debug production OAuth gateway regression"}]
    with patch("hermes_cli.config.load_config", return_value=_enabled_cfg()):
        first = resolve_openai_smart_route(agent, messages, is_codex_backend=True)
        messages.extend(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
                {"role": "tool", "tool_call_id": "1", "content": "ok"},
            ]
        )
        second = resolve_openai_smart_route(agent, messages, is_codex_backend=True)

    assert first.route == second.route == "sol"
    assert second.pinned is True
    assert second.new_user_turn is False
    assert second.route_changed is False


def test_sol_to_terra_downgrade_requires_consecutive_clear_turns():
    agent = _agent()
    with patch("hermes_cli.config.load_config", return_value=_enabled_cfg()):
        initial = resolve_openai_smart_route(
            agent,
            [{"role": "user", "content": "debug the production gateway"}],
            is_codex_backend=True,
        )
        held = resolve_openai_smart_route(
            agent,
            [
                {"role": "user", "content": "debug the production gateway"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "explain this routine update"},
            ],
            is_codex_backend=True,
        )
        switched = resolve_openai_smart_route(
            agent,
            [
                {"role": "user", "content": "debug the production gateway"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "explain this routine update"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "review this standard tenant configuration"},
            ],
            is_codex_backend=True,
        )

    assert initial.route == "sol"
    assert held.route == "sol"
    assert held.reason.startswith("sticky_sol_pending_terra_")
    assert switched.route == "terra"
    assert switched.route_changed is True
    assert switched.previous_model == "gpt-5.6-sol"


def test_explicit_easy_request_can_downgrade_immediately():
    agent = _agent()
    with patch("hermes_cli.config.load_config", return_value=_enabled_cfg()):
        resolve_openai_smart_route(
            agent,
            [{"role": "user", "content": "debug the production gateway"}],
            is_codex_backend=True,
        )
        decision = resolve_openai_smart_route(
            agent,
            [
                {"role": "user", "content": "debug the production gateway"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "quickly summarize this in bullets"},
            ],
            is_codex_backend=True,
        )

    assert decision.route == "luna"
    assert decision.route_changed is True


def test_route_switch_clears_only_encrypted_reasoning_and_keeps_replay_enabled():
    messages = [
        {"role": "user", "content": "hard task"},
        {
            "role": "assistant",
            "content": "answer",
            "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "secret"}],
            "codex_message_items": [{"type": "message", "role": "assistant", "content": []}],
        },
        {"role": "user", "content": "quick summary"},
    ]
    decision = SimpleNamespace(
        enabled=True,
        route_changed=True,
        clear_reasoning_on_model_switch=True,
    )

    stats = clear_codex_reasoning_on_route_change(messages, decision)

    assert stats == {"messages": 1, "items": 1}
    assert "codex_reasoning_items" not in messages[1]
    assert "codex_message_items" in messages[1]


def test_build_api_kwargs_applies_route_and_clears_reasoning_on_switch():
    from agent.chat_completion_helpers import build_api_kwargs

    class FakeTransport:
        def build_kwargs(self, **kwargs):
            return kwargs

    agent = _agent()
    agent.tools = []
    agent.api_mode = "codex_responses"
    agent.base_url = "https://chatgpt.com/backend-api/codex"
    agent._base_url_hostname = "chatgpt.com"
    agent._base_url_lower = "https://chatgpt.com/backend-api/codex"
    agent.session_id = "test-session"
    agent.max_tokens = None
    agent.request_overrides = {}
    agent._codex_reasoning_replay_enabled = True
    agent._get_transport = lambda: FakeTransport()
    agent._prepare_messages_for_non_vision_model = lambda messages: messages
    agent._resolved_api_call_timeout = lambda: None
    agent._github_models_reasoning_extra_body = lambda: None

    hard_messages = [{"role": "user", "content": "debug production OAuth gateway regression"}]
    with patch("hermes_cli.config.load_config", return_value=_enabled_cfg()):
        hard_kwargs = build_api_kwargs(agent, hard_messages)
        switched_messages = [
            {"role": "user", "content": "debug production OAuth gateway regression"},
            {
                "role": "assistant",
                "content": "done",
                "codex_reasoning_items": [
                    {"type": "reasoning", "encrypted_content": "old-sol-reasoning"}
                ],
            },
            {"role": "user", "content": "quickly summarize this in bullets"},
        ]
        easy_kwargs = build_api_kwargs(agent, switched_messages)

    assert hard_kwargs["model"] == "gpt-5.6-sol"
    assert easy_kwargs["model"] == "gpt-5.6-luna"
    assert easy_kwargs["reasoning_config"] == {"enabled": False, "effort": "none"}
    assert "codex_reasoning_items" not in switched_messages[1]
    assert agent._codex_reasoning_replay_enabled is True
    assert agent._last_openai_smart_route["route_changed"] is True


def test_effective_model_display_uses_base_until_first_route_then_effective_model():
    agent = _agent()
    assert effective_model_display(agent, "gpt-5.6-sol", routing_enabled=True) == (
        "gpt-5.6-sol",
        "base; awaiting route",
    )

    agent._last_openai_smart_route = {
        "enabled": True,
        "route": "terra",
        "model": "gpt-5.6-terra",
    }
    assert effective_model_display(agent, "gpt-5.6-sol", routing_enabled=True) == (
        "gpt-5.6-terra",
        "terra; routed",
    )


def test_cli_model_display_uses_route_state():
    from cli import HermesCLI

    cli = object.__new__(HermesCLI)
    cli.config = _enabled_cfg()
    cli.model = "gpt-5.6-sol"
    cli.provider = "openai-codex"
    cli.agent = _agent()

    assert cli._smart_routing_model_display() == (
        "gpt-5.6-sol",
        "base; awaiting route",
    )
    cli.agent._last_openai_smart_route = {
        "enabled": True,
        "route": "luna",
        "model": "gpt-5.6-luna",
    }
    assert cli._smart_routing_model_display() == (
        "gpt-5.6-luna",
        "luna; routed",
    )


def test_routed_model_usage_tracks_cache_efficiency_per_effective_model():
    agent = _agent()
    agent.session_routed_model_usage = {}
    agent._last_openai_smart_route = {
        "enabled": True,
        "route": "sol",
        "model": "gpt-5.6-sol",
    }
    usage = SimpleNamespace(
        prompt_tokens=1000,
        input_tokens=800,
        output_tokens=120,
        cache_read_tokens=600,
        cache_write_tokens=0,
        reasoning_tokens=40,
    )

    first = record_routed_model_usage(agent, usage)
    second = record_routed_model_usage(agent, usage)

    assert effective_routed_model(agent) == ("gpt-5.6-sol", "sol")
    assert first is second
    assert second == {
        "route": "sol",
        "api_calls": 2,
        "prompt_tokens": 2000,
        "input_tokens": 1600,
        "output_tokens": 240,
        "cache_read_tokens": 1200,
        "cache_write_tokens": 0,
        "reasoning_tokens": 80,
    }

    agent._last_openai_smart_route = {
        "enabled": True,
        "route": "luna",
        "model": "gpt-5.6-luna",
    }
    record_routed_model_usage(agent, usage)
    assert agent.session_routed_model_usage["gpt-5.6-luna"]["api_calls"] == 1
    assert agent.session_routed_model_usage["gpt-5.6-luna"]["cache_read_tokens"] == 600


def test_resolve_disabled_preserves_base_model():
    with patch("hermes_cli.config.load_config", return_value={}):
        decision = resolve_openai_smart_route(
            _agent(),
            [{"role": "user", "content": "debug oauth"}],
            is_codex_backend=True,
        )
    assert decision.enabled is False
    assert decision.model == "gpt-5.6-sol"

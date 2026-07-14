"""Profile-gated OpenAI Codex smart routing.

The router runs inside Hermes' existing ``openai-codex`` transport so OAuth,
fallbacks, and billing posture remain unchanged. Routing is deterministic,
pinned for a complete user turn/tool loop, and optionally sticky across turns
to avoid needless model churn and prompt-cache misses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Any, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class OpenAISmartRouteDecision:
    enabled: bool
    route: str
    model: str
    reasoning_config: Optional[Dict[str, Any]]
    reason: str
    latest_user_message: str
    previous_model: str = ""
    route_changed: bool = False
    pinned: bool = False
    new_user_turn: bool = True
    downgrade_streak: int = 0
    clear_reasoning_on_model_switch: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _cfg_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "enabled"}
    return default


def _cfg_int(value: Any, default: int, *, minimum: int = 1, maximum: int = 20) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _text_from_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(part for part in parts if part)
    try:
        return str(content)
    except Exception:
        return ""


_INJECTED_MEMORY_CONTEXT_RE = re.compile(
    r"\n*<memory-context>.*?</memory-context>\s*",
    re.IGNORECASE | re.DOTALL,
)


def _strip_injected_memory_context(text: str) -> str:
    """Remove Honcho auto-injected recall from route-classifier input.

    Hybrid recall appends this block to the latest user message for generation.
    It is authoritative context, but it is not new user intent and must not
    influence per-turn model selection.
    """
    return _INJECTED_MEMORY_CONTEXT_RE.sub("\n", text or "").strip()


def latest_user_message(messages: Iterable[Dict[str, Any]]) -> str:
    """Extract current user intent, excluding transcript and injected memory."""
    if not isinstance(messages, list):
        messages = list(messages or [])
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _strip_injected_memory_context(
            _text_from_content(message.get("content"))
        )
        if text:
            return text
    return ""


def _user_turn_key(messages: Iterable[Dict[str, Any]], latest: str) -> str:
    """Return a stable key for repeated API calls in one user turn.

    The user-message count distinguishes two separate turns that happen to have
    identical text. Tool and assistant messages do not change the key, so every
    API request in a tool loop stays pinned to one model.
    """
    user_count = sum(
        1
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    )
    digest = hashlib.sha256(latest.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{user_count}:{digest}"


_EASY_PATTERNS = [
    r"\b(summarize|summary|tl;dr|recap)\b",
    r"\b(format|reformat|rewrite|polish|humanize|grammar|typo)\b",
    r"\b(extract|list|bullet|table|csv|json)\b",
    r"\b(quick|brief|short|simple)\b",
    r"\b(what time|current date|status|ping)\b",
]

_TERRA_PATTERNS = [
    r"\b(routine|normal|ordinary|standard|minor|low[- ]?risk)\b",
    r"\b(review|explain|compare|discuss|draft|outline|update)\b",
    r"\b(tenant config|config update|status update|messaging priorities)\b",
]

_HARD_PATTERNS = [
    r"\b(architecture|architect|design doc|system design|migration|rollout|hardening)\b",
    r"\b(debug|root cause|race condition|deadlock|segfault|core dump|regression)\b",
    r"\b(refactor|implement|build|modify|patch|fix|test suite|ci|deployment)\b",
    r"\b(kubernetes|docker|tailscale|elestio|oauth|gateway|infra|production)\b",
    r"\b(multi[- ]?step|deep|complex|careful|risk|security|incident)\b",
]


def _matches(patterns: Iterable[str], text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def classify_route(text: str, default_route: str = "terra") -> tuple[str, str]:
    """Classify latest user text into Luna, Terra, or Sol."""
    clean = (text or "").strip()
    default_route = (default_route or "terra").strip().lower()
    if default_route not in {"luna", "terra", "sol"}:
        default_route = "terra"
    if not clean:
        return default_route, f"empty_latest_user_message_default_{default_route}"

    word_count = len(re.findall(r"\w+", clean))
    if _matches(_HARD_PATTERNS, clean):
        return "sol", "hard_keyword"
    if word_count <= 18 and _matches(_EASY_PATTERNS, clean):
        return "luna", "short_easy_keyword"
    if _matches(_EASY_PATTERNS, clean) and word_count <= 80:
        return "luna", "easy_keyword"
    if default_route == "sol" and _matches(_TERRA_PATTERNS, clean):
        return "terra", "terra_keyword_in_sol_biased_profile"
    return default_route, f"default_{default_route}"


def _route_defaults(route: str) -> Dict[str, Any]:
    if route == "sol":
        return {"model": "gpt-5.6-sol", "reasoning_effort": "high"}
    if route == "luna":
        return {"model": "gpt-5.6-luna", "reasoning_effort": "none"}
    return {"model": "gpt-5.6-terra", "reasoning_effort": "medium"}


def _reasoning_config_for_effort(effort: str) -> Optional[Dict[str, Any]]:
    effort = (effort or "medium").strip().lower()
    if effort in {"none", "off", "disabled", "false"}:
        return {"enabled": False, "effort": "none"}
    return {"enabled": True, "effort": effort}


def effective_routed_model(agent: Any, base_model: str = "") -> tuple[str, str]:
    """Return the effective request model and route name for accounting."""
    route = getattr(agent, "_last_openai_smart_route", None) if agent else None
    if isinstance(route, dict) and route.get("enabled") and route.get("model"):
        return str(route["model"]), str(route.get("route") or "smart")
    fallback = base_model or getattr(agent, "model", "") or "unknown"
    return str(fallback), "base"


def record_routed_model_usage(agent: Any, usage: Any) -> Dict[str, Any]:
    """Accumulate cache/token efficiency counters under the effective model.

    The base ``agent.model`` intentionally remains unchanged by smart routing,
    so aggregate session counters alone cannot reveal cache behavior per routed
    model. This map is session-scoped and reset by ``AIAgent.reset_session_state``.
    """
    model, route = effective_routed_model(agent)
    buckets = getattr(agent, "session_routed_model_usage", None)
    if not isinstance(buckets, dict):
        buckets = {}
        agent.session_routed_model_usage = buckets

    bucket = buckets.setdefault(
        model,
        {
            "route": route,
            "api_calls": 0,
            "prompt_tokens": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
        },
    )
    bucket["route"] = route
    bucket["api_calls"] += 1
    for key in (
        "prompt_tokens",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
    ):
        value = getattr(usage, key, 0)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            bucket[key] += int(value)
    return bucket


def effective_model_display(
    agent: Any,
    base_model: str,
    *,
    routing_enabled: bool,
) -> tuple[str, str]:
    """Return the truthful CLI model and route-state labels."""
    route = getattr(agent, "_last_openai_smart_route", None) if agent else None
    if isinstance(route, dict) and route.get("enabled") and route.get("model"):
        route_name = str(route.get("route") or "smart")
        return str(route["model"]), f"{route_name}; routed"
    if routing_enabled:
        return str(base_model or "unknown"), "base; awaiting route"
    return str(base_model or "unknown"), "base"


def clear_codex_reasoning_on_route_change(
    messages: List[Dict[str, Any]],
    decision: Any,
) -> Dict[str, int]:
    """Drop encrypted reasoning at a model boundary without losing text history.

    Ordinary assistant text, tool calls/results, and exact assistant message
    items remain intact. Replay stays enabled, so reasoning generated by the new
    model can be reused during the rest of that turn and later compatible turns.
    """
    if not (
        getattr(decision, "enabled", False)
        and getattr(decision, "route_changed", False)
        and getattr(decision, "clear_reasoning_on_model_switch", True)
    ):
        return {"messages": 0, "items": 0}

    stripped_messages = 0
    stripped_items = 0
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        items = message.pop("codex_reasoning_items", None)
        if isinstance(items, list) and items:
            stripped_messages += 1
            stripped_items += len(items)
    return {"messages": stripped_messages, "items": stripped_items}


def resolve_openai_smart_route(
    agent: Any,
    messages: List[Dict[str, Any]],
    *,
    is_codex_backend: bool,
) -> OpenAISmartRouteDecision:
    """Resolve a sticky, per-user-turn smart-route decision for Codex."""
    current_model = str(getattr(agent, "model", "") or "")
    current_reasoning = getattr(agent, "reasoning_config", None)
    latest = latest_user_message(messages)

    if not is_codex_backend or getattr(agent, "provider", None) != "openai-codex":
        return OpenAISmartRouteDecision(
            False, "disabled", current_model, current_reasoning,
            "not_openai_codex_backend", latest,
        )

    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
    except Exception as exc:
        return OpenAISmartRouteDecision(
            False, "disabled", current_model, current_reasoning,
            f"config_load_failed:{exc}", latest,
        )

    routing_cfg = cfg.get("openai_smart_routing") if isinstance(cfg, dict) else None
    if not isinstance(routing_cfg, dict) or not _cfg_bool(routing_cfg.get("enabled"), False):
        return OpenAISmartRouteDecision(
            False, "disabled", current_model, current_reasoning,
            "config_disabled", latest,
        )

    turn_key = _user_turn_key(messages, latest)
    state = getattr(agent, "_openai_smart_route_state", None)
    if not isinstance(state, dict):
        state = {}

    saved_decision = state.get("decision")
    if state.get("turn_key") == turn_key and isinstance(saved_decision, dict):
        pinned = dict(saved_decision)
        pinned.update(
            pinned=True,
            new_user_turn=False,
            route_changed=False,
            reason=f"pinned_same_user_turn:{saved_decision.get('reason', 'unknown')}",
        )
        return OpenAISmartRouteDecision(**pinned)

    default_route = str(routing_cfg.get("default_route") or "terra").strip().lower()
    candidate_route, reason = classify_route(latest, default_route=default_route)

    stickiness_cfg = routing_cfg.get("stickiness")
    if not isinstance(stickiness_cfg, dict):
        stickiness_cfg = {}
    stickiness_enabled = _cfg_bool(stickiness_cfg.get("enabled"), True)
    downgrade_after = _cfg_int(stickiness_cfg.get("downgrade_after_turns"), 2)
    clear_reasoning = _cfg_bool(
        stickiness_cfg.get("clear_reasoning_on_model_switch"), True
    )

    previous_route = str(state.get("route") or "")
    previous_model = str(state.get("model") or "")
    downgrade_streak = int(state.get("downgrade_streak") or 0)
    route = candidate_route

    # Escalations to Sol and explicit easy requests are immediate. A Sol→Terra
    # downgrade requires consecutive clear Terra turns, preventing short
    # continuation messages from evicting a complex workstream from Sol.
    explicit_easy = candidate_route == "luna" and reason in {
        "short_easy_keyword",
        "easy_keyword",
    }
    if (
        stickiness_enabled
        and previous_route == "sol"
        and candidate_route == "terra"
        and not explicit_easy
    ):
        downgrade_streak += 1
        if downgrade_streak < downgrade_after:
            route = "sol"
            reason = f"sticky_sol_pending_terra_{downgrade_streak}_of_{downgrade_after}"
        else:
            downgrade_streak = 0
    else:
        downgrade_streak = 0

    routes_cfg = routing_cfg.get("routes")
    if not isinstance(routes_cfg, dict):
        routes_cfg = {}
    route_cfg = routes_cfg.get(route)
    if not isinstance(route_cfg, dict):
        route_cfg = {}
    defaults = _route_defaults(route)
    model = str(route_cfg.get("model") or defaults["model"]).strip() or current_model
    effort = str(route_cfg.get("reasoning_effort") or defaults["reasoning_effort"]).strip()
    reasoning_config = _reasoning_config_for_effort(effort)
    route_changed = bool(previous_model and previous_model != model)

    decision = OpenAISmartRouteDecision(
        True,
        route,
        model,
        reasoning_config,
        reason,
        latest,
        previous_model=previous_model,
        route_changed=route_changed,
        pinned=False,
        new_user_turn=True,
        downgrade_streak=downgrade_streak,
        clear_reasoning_on_model_switch=clear_reasoning,
    )
    agent._openai_smart_route_state = {
        "turn_key": turn_key,
        "route": route,
        "model": model,
        "downgrade_streak": downgrade_streak,
        "decision": decision.to_dict(),
    }
    return decision

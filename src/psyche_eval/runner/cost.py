"""Pre-run token and cost upper bounds. No provider calls are made.

The bound assumes every assistant reply uses the full ``max_tokens`` budget, so it is a ceiling,
not a forecast. Token counts use the same bytes/3 heuristic as the runner's rate limiter.
Generated (non-scripted) user messages have unknown length; ``user_tokens`` stands in for them.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

MESSAGE_OVERHEAD = 8  # per-message framing, matching the runner's rate-limit estimate


def approx_tokens(text: str) -> int:
    return len(text.encode("utf-8")) // 3 + MESSAGE_OVERHEAD


def conversation_tokens(user_lengths: List[int], system_tokens: int, max_tokens: int,
                        history_mode: str = "full", recent_turns: int = 3) -> Dict[str, int]:
    """Upper-bound input/output tokens for one conversation of len(user_lengths) turns."""
    reply = max_tokens + MESSAGE_OVERHEAD
    total_in = 0
    for k, current in enumerate(user_lengths):
        if history_mode == "last_turn":
            prior = []
        elif history_mode == "recent":
            prior = user_lengths[max(0, k - recent_turns):k]
        else:
            prior = user_lengths[:k]
        total_in += system_tokens + sum(u + reply for u in prior) + current
    return {"requests": len(user_lengths), "input_tokens": total_in,
            "output_tokens": len(user_lengths) * max_tokens}


def _price(deployment: Dict[str, Any], key: str) -> Optional[float]:
    value = deployment.get(key)
    return float(value) if value is not None else None


def estimate_run_cost(config, scenarios, user_tokens: int = 150) -> Dict[str, Any]:
    """Per-model and total upper bounds for a validated RunConfig and its selected scenarios."""
    system_tokens = approx_tokens(config.system_prompt)
    per_conversation = []
    for scenario in scenarios:
        lengths = ([approx_tokens(m) for m in scenario.scripted_messages] if scenario.scripted_messages
                   else [user_tokens + MESSAGE_OVERHEAD] * scenario.max_turns)
        per_conversation.append(conversation_tokens(lengths, system_tokens, config.max_tokens,
                                                    config.history_mode, config.recent_turns))
    repeats = len(config.seeds) * config.replicates
    deployments = (config.provider_config or {}).get("deployments", {}) if config.provider == "azure" else {}
    models, total_cost, priced = {}, 0.0, True
    for model in config.models:
        requests = sum(c["requests"] for c in per_conversation) * repeats
        tokens_in = sum(c["input_tokens"] for c in per_conversation) * repeats
        tokens_out = sum(c["output_tokens"] for c in per_conversation) * repeats
        deployment = deployments.get(model, {})
        price_in = _price(deployment, "input_cost_per_million")
        price_out = _price(deployment, "output_cost_per_million")
        cost = None
        if config.provider == "mock":
            cost = 0.0
        elif price_in is not None and price_out is not None:
            cost = round(tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out, 4)
        if cost is None:
            priced = False
        else:
            total_cost += cost
        models[model] = {"requests": requests, "max_input_tokens": tokens_in,
                         "max_output_tokens": tokens_out, "max_cost_usd": cost}
    notes = ["Upper bound: assumes every reply uses the full max_tokens budget."]
    if any(not s.scripted_messages for s in scenarios):
        notes.append(f"Generated user messages assumed at {user_tokens} tokens each.")
    if not priced:
        notes.append("Set input_cost_per_million and output_cost_per_million on each deployment to price it.")
    if (config.scoring or {}).get("use_llm_judge"):
        notes.append("Judge scoring is billed separately at score time and is not included.")
    return {"models": models,
            "total_requests": sum(m["requests"] for m in models.values()),
            "max_cost_usd": round(total_cost, 4) if priced else None,
            "notes": notes}

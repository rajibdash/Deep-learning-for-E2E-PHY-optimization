"""Decision policies for the campaign orchestrator.

The orchestrator computes the set of *legal* actions for the current state and
a policy picks one of them. Whatever a policy answers, it cannot skip a step or
release an unassessed model, because such actions are never offered.

``RuleBasedPolicy`` is deterministic: it always takes the productive action.

``LLMPolicy`` lets a language model make the same choice. It is given a
``complete(prompt) -> str`` callable by the caller; this package contains no
model client and makes no network calls. The reply must be a JSON object
``{"action": "...", "reason": "..."}``. A malformed reply, an unknown action or
an error raised by the callable falls back to the rule-based policy, and the
rejection is recorded in the decision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Sequence

ACTIONS = ("plan", "train", "evaluate", "analyze", "release", "stop")
_MAX_REASON = 300


@dataclass(frozen=True)
class CampaignState:
    round: int
    max_rounds: int
    budget_remaining: int
    budget_total: int
    planned: bool
    trained: bool
    evaluated: bool
    assessed: bool
    recommendation: str | None
    released: bool
    summary: str = ""


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    source: str


def legal_actions(state: CampaignState) -> tuple[str, ...]:
    """Actions allowed in ``state``; the productive one comes first, ``stop`` is always last."""
    if state.released:
        return ("stop",)
    if state.assessed:
        if state.recommendation == "release":
            return ("release", "stop")
        if state.round + 1 < state.max_rounds and state.budget_remaining > 0:
            return ("plan", "stop")
        return ("stop",)
    if state.evaluated:
        return ("analyze", "stop")
    if state.trained:
        return ("evaluate", "stop")
    if state.planned:
        return ("train", "stop") if state.budget_remaining > 0 else ("stop",)
    return ("plan", "stop")


class RuleBasedPolicy:
    def decide(self, state: CampaignState, legal: Sequence[str]) -> Decision:
        action = legal[0]
        if action == "stop":
            if state.released:
                reason = "the model has been released"
            elif state.assessed:
                reason = "no further round is possible (rounds or budget exhausted)"
            else:
                reason = "the training budget is exhausted"
        else:
            reason = "next step of the campaign"
        return Decision(action, reason, "rule")


def build_prompt(state: CampaignState, legal: Sequence[str]) -> str:
    return (
        "You steer an automated experiment campaign that trains a communications autoencoder.\n"
        f"Round {state.round + 1} of {state.max_rounds}. "
        f"Training budget left: {state.budget_remaining} of {state.budget_total} gradient steps.\n"
        f"Status: planned={state.planned}, trained={state.trained}, evaluated={state.evaluated}, "
        f"assessed={state.assessed}, recommendation={state.recommendation}, released={state.released}.\n"
        f"Latest findings: {state.summary or 'none yet'}\n"
        f"Choose exactly one action from {list(legal)}.\n"
        'Answer with a JSON object only: {"action": "<action>", "reason": "<one sentence>"}'
    )


class LLMPolicy:
    def __init__(self, complete: Callable[[str], str], fallback: RuleBasedPolicy | None = None) -> None:
        self.complete = complete
        self.fallback = fallback or RuleBasedPolicy()

    def decide(self, state: CampaignState, legal: Sequence[str]) -> Decision:
        try:
            reply = self.complete(build_prompt(state, legal))
            action, reason = _parse_reply(reply)
        except Exception as error:  # noqa: BLE001 - any failure of the external model must fall back
            return self._fallback(state, legal, f"model reply unusable ({type(error).__name__})")
        if action not in legal:
            return self._fallback(state, legal, f"model chose '{action}', which is not allowed here")
        return Decision(action, reason, "llm")

    def _fallback(self, state: CampaignState, legal: Sequence[str], why: str) -> Decision:
        decision = self.fallback.decide(state, legal)
        return Decision(decision.action, f"{why}; rule-based fallback: {decision.reason}", "rule")


def _parse_reply(reply: Any) -> tuple[str, str]:
    if not isinstance(reply, str):
        raise TypeError("reply must be a string")
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    document = json.loads(reply[start : end + 1])
    if not isinstance(document, dict) or not isinstance(document.get("action"), str):
        raise ValueError("reply needs a string 'action'")
    reason = document.get("reason", "")
    return document["action"].strip().lower(), str(reason)[:_MAX_REASON]

"""Permission policy: decide whether a tool call may run.

Every tool call gets a ``Decision`` before it runs: a ``Verdict`` plus a short reason
(D-6).
- ``ALLOW``: run it.
- ``ASK``: run it only if the injected ``Approver`` says yes.
- ``DENY``: never run it; the model gets an error result that includes the reason, so
  it can change approach instead of retrying the same call.

The policy only *decides*. Asking the human is the front-end's job: the CLI's approver
prompts on stdin, while the API's approver might auto-deny or use an allow-list. This
keeps the agent core free of ``input()``.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from harness.types import ToolCall


class Verdict(StrEnum):
    """What the policy says to do with a call."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class Decision(BaseModel):
    """The outcome of a permission check: a verdict and why.

    ``reason`` is short and human-readable (e.g. ``"read-only tool"``, ``"no rule for
    run_tests; default is ask"``). The CLI shows it when asking, and the loop puts it in
    the error result when a call is denied.
    """

    model_config = ConfigDict(frozen=True)

    verdict: Verdict
    reason: str


class PermissionPolicy:
    """Rule-based policy: a decision per tool name, plus a default for everything else.

    Example: ``PermissionPolicy({"read_file": Verdict.ALLOW, "list_dir": Verdict.ALLOW},
    default=Verdict.ASK)``.
    """

    def __init__(
        self,
        rules: Mapping[str, Verdict],
        *,
        default: Verdict = Verdict.ASK,
    ) -> None:
        """Store the per-tool rules and the default.

        Design question: is ``ASK`` the right default for unknown tools (fail safe), or
        ``DENY``? Tools from MCP servers (M4) will arrive under names you did not write
        rules for.
        """
        self._rules = dict(rules)
        self.default = default

    def decide(self, call: ToolCall) -> Decision:
        """Return the decision for this call.

        Behaviour:
            - The tool's rule if it has one, otherwise the default.
            - Always fill in ``reason``, saying which applied: e.g. ``"rule for
              read_file: allow"`` or ``"no rule for run_tests; default is ask"``.
              Should rules carry their own reason text (``Mapping[str, Decision]``
              instead of ``Mapping[str, Verdict]``)? Decide when you write the rules.

        Open questions (decide now or in M3):
            - Should rules ever look at the arguments, not just the tool name? (E.g.
              ``read_file`` allowed inside the repo, but ``.env`` denied.)
            - Should a rule that cannot be evaluated fall back to ``DENY``?
        """
        verdict = self._rules.get(call.name)
        if verdict is None:
            return Decision(
                verdict=self.default, reason=f"no rule for {call.name}; default is {self.default}"
            )
        return Decision(verdict=verdict, reason=f"rule for {call.name}: {verdict}")


class Approver(Protocol):
    """Asks someone whether a tool call marked ``ASK`` may run. Injected by the front-end.

    It returns only yes or no. When the user refuses, the loop builds the reason for
    the model itself (e.g. ``"refused by the user"``).

    ``Protocol`` rather than an ABC so that any object with a matching ``approve``
    method works, including a test double, without inheriting.
    """

    async def approve(self, call: ToolCall) -> bool:
        """Return ``True`` to run the call, ``False`` to refuse it.

        The ``Decision`` is not passed in. If the CLI should show the policy's reason
        while asking, add a ``decision`` parameter here (and to every approver).
        """
        ...


class AutoApprover:
    """Gives the same answer to every request. For tests, and for non-interactive runs.

    ``AutoApprover(False)`` is the safe choice for the API until a real approval flow
    exists.
    """

    def __init__(self, answer: bool) -> None:
        self.answer = answer

    async def approve(self, call: ToolCall) -> bool:
        """Return the fixed answer, ignoring ``call``."""
        return self.answer

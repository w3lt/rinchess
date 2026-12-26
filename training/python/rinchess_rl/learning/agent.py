"""A network together with what it may see.

A position with exchanged colors and reflected ranks is the same position to the player who
is to move. ``Observation`` already shows it in the same way, with one exception:
``side_to_move`` tells White from Black. An agent does not see it, so it cannot learn that
one color is better than the other by itself.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from os import PathLike
from typing import Any, Literal

import torch
from torch import Tensor, nn

from rinchess_rl.env import CONTEXT_FIELDS, Observation
from rinchess_rl.model.decoder import QValues
from rinchess_rl.model.inputs import ModelInputs, prepare
from rinchess_rl.model.network import QNetwork
from rinchess_rl.model.storage import from_state, to_state
from rinchess_rl.model.validity import require_valid

POLICY_VERSION = 1
AGENT_FORMAT = "rinchess-agent"

_SIDE = CONTEXT_FIELDS.index("side_to_move")


@dataclass(frozen=True, slots=True)
class InputPolicy:
    """Which of the inputs reach the network. Stored with every agent."""

    side_to_move: Literal["hidden", "visible"] = "hidden"
    """``hidden`` replaces the absolute color by 0. ``visible`` is phase IV-B."""

    def __post_init__(self) -> None:
        """Reject unknown choices."""
        if self.side_to_move not in ("hidden", "visible"):
            raise ValueError(
                f"side_to_move must be 'hidden' or 'visible', not {self.side_to_move!r}"
            )

    def apply(self, inputs: ModelInputs) -> ModelInputs:
        """Return what the network may see. The argument stays as it is."""
        if self.side_to_move == "visible":
            return inputs
        context = inputs.context.clone()
        context[:, _SIDE] = 0
        return replace(inputs, context=context)

    def to_dict(self) -> dict[str, Any]:
        """Return the policy and its version, for JSON and files."""
        return {"version": POLICY_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "InputPolicy":
        """Read the result of ``to_dict``. Everything must be present and known."""
        if set(values) != {"version", "side_to_move"} or values["version"] != POLICY_VERSION:
            raise ValueError(f"not an input policy of version {POLICY_VERSION}: {dict(values)}")
        return cls(side_to_move=values["side_to_move"])


class Agent(nn.Module):
    """Values all actions like its network, but always through its input policy.

    Training, play, and evaluation use the agent and never the network directly.

    The learner changes the network in place, for all agents that contain it. During a step, and
    forever if the step fails, they raise ``InvalidNetworkError`` instead of returning values or
    their state. Copies and files from before the step are independent.
    """

    def __init__(self, network: QNetwork, policy: InputPolicy | None = None) -> None:
        """Combine a network, which is not copied, with a policy."""
        super().__init__()
        self.network = network
        self.policy = policy or InputPolicy()
        self.register_state_dict_pre_hook(_refuse_invalid)  # type: ignore[no-untyped-call]

    def forward(self, inputs: ModelInputs) -> Tensor:
        """Return ``[B, M]`` finite values, 0 for padding."""
        return self.evaluate(inputs).q

    def evaluate(self, inputs: ModelInputs) -> QValues:
        """Return the values together with the parts of the dueling head."""
        require_valid(self, self.network)
        return self.network.evaluate(self.policy.apply(inputs))

    def prepare(self, observation: Observation, *, perspective: str) -> ModelInputs:
        """Prepare an observation for this agent, on its device.

        The result still contains everything. The policy is applied when it is evaluated.
        """
        device = next(self.parameters()).device
        return prepare(observation, self.network.config, device, perspective=perspective)


def _refuse_invalid(agent: Agent, prefix: str, keep_vars: bool) -> None:
    """Keep an unknown state out of files and copies, before ``state_dict`` returns it."""
    require_valid(agent, agent.network)


def save_agent(agent: Agent, path: str | PathLike[str]) -> None:
    """Write the network, its configuration, and the input policy.

    ``load_model`` refuses the file, because it would lose the policy.
    """
    require_valid(agent)  # And below for the network.
    state = {
        "format": AGENT_FORMAT,
        "input_policy": agent.policy.to_dict(),
        "network": to_state(agent.network),
    }
    torch.save(state, path)


def load_agent(path: str | PathLike[str], device: torch.device | str = "cpu") -> Agent:
    """Read a file of ``save_agent``. The file cannot run code."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != AGENT_FORMAT:
        raise ValueError("this is no file of save_agent, so its input policy is unknown")
    policy = InputPolicy.from_dict(state["input_policy"])
    return Agent(from_state(state["network"]), policy).to(device)

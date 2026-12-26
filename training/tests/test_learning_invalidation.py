"""Networks that a failed step has left in an unknown state cannot be used by mistake."""

import copy
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from rinchess_rl import Start, VectorChessEnv  # noqa: E402
from rinchess_rl.learning import (  # noqa: E402
    Agent,
    ChessTransitions,
    InvalidNetworkError,
    Learner,
    LearnerInvalidError,
    NonfiniteError,
    learner,
    load_agent,
    record_step,
    save_agent,
)
from rinchess_rl.model import (  # noqa: E402
    ModelInputs,
    QNetwork,
    build_model,
    preset,
    save_model,
    select_greedy,
)


def transitions() -> ChessTransitions:
    """Return a mate and a move after which the game goes on."""
    env = VectorChessEnv(2, draw_policy="explicit", history=8)
    before = env.reset([Start(moves="f2f3 e7e5 g2g4"), Start()])
    actions = env.random_actions(0)
    actions[0] = env.action_names(0).index("d8h4")
    return record_step(before, actions, env.step(actions, before.generation), perspective="actor")


GAMES = transitions()


def new_agent() -> Agent:
    return Agent(build_model(preset("tiny", blocks=1), seed=0))


def interrupt_step(trained: Learner[ModelInputs]) -> None:
    """Let the next step change parameters and then be interrupted."""
    step = trained.optimizer.step

    def interrupted(*_: object) -> None:
        step()
        raise KeyboardInterrupt

    trained.optimizer.step = interrupted  # type: ignore[method-assign, assignment]


def corrupt_step(trained: Learner[ModelInputs]) -> None:
    """Let the next step write NaN into a parameter."""
    step = trained.optimizer.step
    parameter = next(p for p in trained.online.parameters() if p.requires_grad)

    def corrupted(*_: object) -> None:
        step()
        with torch.no_grad():
            parameter.fill_(math.nan)

    trained.optimizer.step = corrupted  # type: ignore[method-assign, assignment]


def break_learner(
    trained: Learner[ModelInputs], how: Callable[[Learner[ModelInputs]], None] = interrupt_step
) -> None:
    batch = GAMES.encode(trained.online)  # type: ignore[arg-type]
    how(trained)
    with pytest.raises((KeyboardInterrupt, NonfiniteError)):
        trained.update(batch)


def assert_refused(agent: Agent, path: Path) -> None:
    """Check inference and every way to export an agent."""
    inputs = agent.prepare(GAMES.before, perspective="actor")
    uses: list[Callable[[], object]] = [
        lambda: agent(inputs),
        lambda: agent.evaluate(inputs),
        lambda: save_agent(agent, path),
        lambda: save_model(agent.network, path),
        agent.state_dict,
        lambda: torch.nn.ModuleList([agent]).state_dict(),
        lambda: Learner(agent),
        lambda: Learner(agent.network),
    ]
    for use in uses:
        with pytest.raises(InvalidNetworkError, match="step"):
            use()
    assert not path.exists()


@pytest.mark.parametrize("how", [interrupt_step, corrupt_step])
def test_references_from_before_a_failed_step_are_refused(
    how: Callable[[Learner[ModelInputs]], None], tmp_path: Path
) -> None:
    agent = new_agent()
    trained: Learner[ModelInputs] = Learner(agent)
    target, wrapper = trained.target, Agent(agent.network)
    assert isinstance(target, Agent)
    break_learner(trained, how)
    for one in (agent, target, wrapper, Agent(agent.network), copy.deepcopy(agent)):
        assert_refused(one, tmp_path / "agent.pt")


def test_a_learner_of_the_bare_network_invalidates_its_agents(tmp_path: Path) -> None:
    network = build_model(preset("tiny", blocks=1), seed=0)
    agent = Agent(network)
    trained: Learner[ModelInputs] = Learner(network)
    batch = GAMES.encode(agent)
    interrupt_step(trained)
    with pytest.raises(KeyboardInterrupt):
        trained.update(batch)
    assert_refused(agent, tmp_path / "agent.pt")


def test_another_learner_of_the_same_network_stops_too() -> None:
    agent = new_agent()
    one: Learner[ModelInputs] = Learner(agent)
    two: Learner[ModelInputs] = Learner(agent)
    break_learner(one)
    for use in (lambda: two.online, lambda: two.target, two.apply_gradients):
        with pytest.raises(LearnerInvalidError):
            use()


def test_loading_parameters_does_not_repair_an_agent() -> None:
    agent, good = new_agent(), new_agent()
    break_learner(Learner(agent))
    agent.load_state_dict(good.state_dict())
    with pytest.raises(InvalidNetworkError):
        agent(good.prepare(GAMES.before, perspective="actor"))


def test_copies_and_files_from_before_the_step_stay_usable(tmp_path: Path) -> None:
    agent = new_agent()
    inputs = agent.prepare(GAMES.before, perspective="actor")
    expected = agent(inputs).detach()
    snapshot = copy.deepcopy(agent)
    save_agent(agent, tmp_path / "agent.pt")
    break_learner(Learner(agent))
    for one in (snapshot, load_agent(tmp_path / "agent.pt")):
        assert torch.equal(one(inputs), expected)
        Learner(one)


def check_good_steps(module: ModuleType) -> None:
    agent = new_agent()
    trained = module.Learner(agent)
    for _ in range(2):
        trained.update(GAMES.encode(agent))
    for one in (agent, trained.target, copy.deepcopy(agent)):
        select_greedy(
            one(one.prepare(GAMES.before, perspective="actor")),
            torch.from_numpy(GAMES.before.legal_mask),
        )
        assert one.state_dict()


def test_good_steps_and_rejected_batches_leave_agents_usable() -> None:
    check_good_steps(learner)
    agent = new_agent()
    trained: Learner[ModelInputs] = Learner(agent)
    batch = GAMES.encode(agent)
    handle = next(agent.parameters()).register_hook(lambda gradient: gradient * math.nan)  # type: ignore[no-untyped-call]
    with pytest.raises(NonfiniteError):
        trained.update(batch)
    handle.remove()
    agent(batch.inputs)
    trained.target(batch.inputs)


def test_the_marks_are_not_in_files_or_in_the_state(tmp_path: Path) -> None:
    agent = new_agent()
    names = set(agent.state_dict())
    trained: Learner[ModelInputs] = Learner(agent)
    trained.update(GAMES.encode(agent))
    assert set(agent.state_dict()) == names
    assert vars(agent.network).keys() == vars(new_agent().network).keys()
    save_agent(agent, tmp_path / "agent.pt")
    assert isinstance(load_agent(tmp_path / "agent.pt").network, QNetwork)


def check_retained(module: ModuleType) -> None:
    agent = new_agent()
    trained = module.Learner(agent)
    batch = GAMES.encode(agent)
    interrupt_step(trained)
    with pytest.raises(KeyboardInterrupt):
        trained.update(batch)
    try:
        agent(batch.inputs)
    except InvalidNetworkError:
        return
    raise AssertionError("an agent in an unknown state was used")


@pytest.mark.parametrize(
    ("old", "new", "check"),
    [
        ("mark_invalid(self._modules, reason)", "pass", check_retained),
        ("mark_valid(self._modules)", "pass", check_good_steps),
    ],
)
def test_deliberate_errors_are_caught(
    old: str, new: str, check: Callable[[ModuleType], None]
) -> None:
    check(learner)
    with pytest.raises((AssertionError, RuntimeError)):  # Also classes of the mutant.
        check(mutant(learner, old, new))

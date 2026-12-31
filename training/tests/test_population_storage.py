"""Variants with equal weights, their files, and the diagnostics of both mechanisms."""

import copy
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from learner_check import example_transitions  # noqa: E402
from population_cases import smoke  # noqa: E402
from rinchess_rl.learning import (  # noqa: E402
    Agent,
    InputPolicy,
    Learner,
    legal_argmax,
    load_agent,
    save_agent,
)
from rinchess_rl.model import (  # noqa: E402
    build_model,
    load_model,
    parameter_count,
    prepare,
    preset,
    save_model,
)
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    PILOT_VARIANTS,
    VARIANTS,
    ExportedAgent,
    load_exported,
    manifest,
    save_exported,
    smoke_config,
)
from rinchess_rl.population.probes import (  # noqa: E402
    architecture_report,
    greedy_agreement,
    probe_observation,
    state_on_cpu,
    with_weights,
)
from rinchess_rl.population.storage import export_state, import_state  # noqa: E402
from rinchess_rl.population.weights import fingerprint  # noqa: E402

TINY = preset("tiny")


def exported(name: str = "beta", seed: int = 0) -> ExportedAgent:
    variant = PILOT_VARIANTS[name]
    agent = Agent(build_model(variant.configure(TINY), seed=seed))
    return ExportedAgent(name, variant, agent, generation=3, updates=700)


def values(agent: Agent) -> Any:
    observation = probe_observation(8)
    inputs = agent.prepare(observation, perspective="actor")
    with torch.no_grad():
        return agent(inputs), inputs.legal_mask


def gradients(name: str) -> tuple[Any, dict[str, Any]]:
    """Return the loss and the gradients of a variant, all with the same weights."""
    agent = exported(name).agent
    learner: Learner[Any] = Learner(agent)
    found = learner.compute_gradients(example_transitions(8).encode(agent))
    return found.loss, {n: p.grad for n, p in agent.named_parameters()}


@pytest.mark.usefixtures("one_thread")
def test_exploration_changes_nothing_but_the_choice() -> None:
    free, exploratory = exported("alpha").agent, exported("delta").agent
    (one, legal), (two, _) = values(free), values(exploratory)
    assert torch.equal(one, two)
    assert torch.equal(legal_argmax(one, legal), legal_argmax(two, legal))
    (loss, expected), (other, found) = gradients("alpha"), gradients("delta")
    assert loss == other
    assert all(torch.equal(expected[key], found[key]) for key in expected)
    for name in ("beta", "gamma"):
        assert not torch.equal(values(exported(name).agent)[0], one)


def test_all_variants_have_the_same_parameters() -> None:
    networks = [build_model(one.configure(TINY), seed=0) for one in VARIANTS.values()]
    assert {parameter_count(network) for network in networks} == {697_420}
    assert len({fingerprint(network) for network in networks}) == 1


@pytest.mark.parametrize("name", AGENTS)
def test_a_file_keeps_the_variant(name: str, tmp_path: Path) -> None:
    original = exported(name)
    path = tmp_path / "agent.pt"
    save_exported(original, path)
    found = load_exported(path)
    assert (found.name, found.variant) == (name, PILOT_VARIANTS[name])
    assert (found.generation, found.updates) == (3, 700)
    assert found.agent.network.config == original.agent.network.config
    assert found.agent.policy == InputPolicy()
    expected, _ = values(original.agent)
    torch.testing.assert_close(values(found.agent)[0], expected, rtol=0, atol=0)
    assert [one.name for one in tmp_path.iterdir()] == ["agent.pt"]
    # Loaders that know nothing about a schedule refuse the file.
    with pytest.raises(ValueError, match="no file of save_agent"):
        load_agent(path)
    with pytest.raises(ValueError, match="no file of save_model"):
        load_model(path)


@pytest.mark.parametrize("name", ["beta", "gamma"])
def test_ordinary_files_keep_the_network_too(name: str, tmp_path: Path) -> None:
    agent = exported(name).agent
    save_agent(agent, tmp_path / "agent.pt")
    save_model(agent.network, tmp_path / "model.pt")
    expected, _ = values(agent)
    assert torch.equal(values(load_agent(tmp_path / "agent.pt"))[0], expected)
    assert load_model(tmp_path / "model.pt").config == agent.network.config
    with pytest.raises(ValueError, match="no exported agent"):
        load_exported(tmp_path / "agent.pt")


def test_later_updates_do_not_change_an_export() -> None:
    population = smoke(warmup=0)
    population.run_generation()
    one = population.exported("gamma")
    state = export_state(one)
    before = fingerprint(one.agent)
    frozen = {key: value.clone() for key, value in state["network"]["parameters"].items()}
    assert population.run_generation().steps == 1
    assert fingerprint(one.agent) == before
    assert fingerprint(population.exported("gamma").agent) != before
    assert all(torch.equal(state["network"]["parameters"][key], frozen[key]) for key in frozen)
    assert (one.generation, one.updates) == (0, 1)


def put(*path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(state: dict[str, Any]) -> None:
        for key in path[:-1]:
            state = state[key]
        state[path[-1]] = value

    return change


def one_value_missing(state: dict[str, Any]) -> None:
    del state["sampler"]


def one_value_broken(state: dict[str, Any]) -> None:
    next(iter(state["network"]["parameters"].values()))[0] = math.nan


def another_type(state: dict[str, Any]) -> None:
    parameters = state["network"]["parameters"]
    key = next(iter(parameters))
    parameters[key] = parameters[key].double()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (put("format", value="rinchess-agent"), "no exported agent"),
        (put("version", value=2), "version is 2"),
        (put("surprise", value=1), "surprise"),
        (one_value_missing, "sampler"),
        (put("sampler", value=9), "sampler is 9"),
        (put("variant", "name", value="other"), "unknown or changed variant"),
        (put("variant", "version", value=2), "unknown or changed variant"),
        (put("variant", value="relational"), "unknown or changed variant"),
        (put("variant", value=None), "unknown or changed variant"),
        (put("variant", "gated_sum", value="scaled"), "unknown or changed variant"),
        (put("variant", value=PILOT_VARIANTS["alpha"].to_dict()), "not the variant 'free'"),
        (put("variant", "schedule", "knots", value=[[0, 1.0, 1.0]]), "unknown or changed variant"),
        (put("network", "config", "gated_sum", value="scaled"), "not the variant 'relational'"),
        (put("network", "config", "inspection", value="entmax15"), "not the variant 'relational'"),
        (put("network", "contract", value=99), "tensor contract"),
        (put("input_policy", "side_to_move", value="visible"), "absolute color"),
        (put("agent", value=""), "needs a name"),
        (put("updates", value=-1), "-1 updates"),
        (put("generation", value=-1), "generation -1"),
        (put("generation", value=None), "no completed generation"),
        (one_value_broken, "not finite"),
        (another_type, "another type"),
    ],
)
def test_contradictory_files_are_errors(
    change: Callable[[dict[str, Any]], None], message: str
) -> None:
    state = copy.deepcopy(export_state(exported("beta")))
    change(state)
    with pytest.raises(ValueError, match=message):
        import_state(state)


def test_a_failed_write_keeps_the_earlier_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "agent.pt"
    save_exported(exported("alpha"), path)
    before = path.read_bytes()

    def interrupted(_state: Any, target: Path) -> None:
        target.write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        save_exported(exported("alpha", seed=1), path)
    assert path.read_bytes() == before
    assert [one.name for one in tmp_path.iterdir()] == ["agent.pt"]


def test_probes_describe_both_mechanisms_for_equal_weights() -> None:
    agent = exported("alpha").agent
    torch.manual_seed(0)
    state = torch.random.get_rng_state()
    found = architecture_report(agent, TINY)
    assert torch.equal(torch.random.get_rng_state(), state)
    scaled, plain = found["influence"]["scaled"], found["influence"]["plain"]
    assert [row["pieces"] for row in scaled] == [row["pieces"] for row in plain]
    # The first block of both gets the same inputs, so only the divisor differs there.
    first = [(one, two) for one, two in zip(scaled, plain, strict=True) if one["block"] == 0]
    assert {one["heads"] for one, _ in first} == {"all", "own", "opposing"}
    for one, two in first:
        assert two["relative_rms"] == pytest.approx(one["relative_rms"], rel=1e-5)
        factor = max(1, one["pieces"]) ** 0.5
        assert two["gated_rms"] == pytest.approx(factor * one["gated_rms"], rel=1e-5)
    usual, sparse = found["inspection"]["softmax"], found["inspection"]["entmax15"]
    assert all(row["support_min"] == 64 for row in usual)
    assert all(1 <= row["support_mean"] < 64 for row in sparse)
    assert all(row["entropy_mean"] < 4.16 for row in sparse)
    for rows in (scaled, plain, usual, sparse):
        assert not any(row["nonfinite"] for row in rows)


def test_copies_of_a_state_are_complete_and_independent() -> None:
    network = exported("alpha").agent.network
    network.register_buffer("counts", torch.arange(6).view(2, 3))  # Another type than the others.
    expected, found = network.state_dict(), state_on_cpu(network)
    assert list(found) == list(expected)
    for name, tensor in expected.items():
        assert found[name].dtype == tensor.dtype
        assert torch.equal(found[name], tensor)
        assert found[name].untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr()


def test_probes_use_the_weights_of_the_agent() -> None:
    network = exported("gamma").agent.network
    twin = with_weights(network, network.config)
    inputs = prepare(probe_observation(8), network.config, perspective="actor")
    assert torch.equal(twin(inputs), network(inputs))
    same = {name: exported(name).agent for name in ("alpha", "delta")}
    found = greedy_agreement(same, ("alpha", "delta"))
    assert (found["equal_choices"], found["largest_difference"]) == (found["positions"], 0)
    other = {"alpha": same["alpha"], "delta": exported("delta", seed=1).agent}
    assert greedy_agreement(other, ("alpha", "delta"))["largest_difference"] > 0


def test_a_manifest_shows_what_was_changed_and_names_nobody() -> None:
    config = smoke_config(seed=5)
    found = manifest(config, "cpu")
    assert found["seeds"]["networks"] == config.initial_seeds()
    assert found["configuration"]["rules"]["draw_policy"] == "auto"
    assert set(found["overrides"]) == {
        "label", "rules", "starts", "replay", "warmup", "batch_size", "replay_ratio",
    }  # fmt: skip
    assert found["configuration"]["replay_ratio"] == "1/3"
    assert found["configuration"]["variants"]["gamma"]["inspection"] == "entmax15"
    assert str(Path.home()) not in str(found)

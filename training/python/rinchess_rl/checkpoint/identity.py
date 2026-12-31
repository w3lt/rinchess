"""``run.json``: what a run is, written once."""

from __future__ import annotations

import secrets
from typing import Any

from rinchess_rl.evaluation.definition import RunEvaluation
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.strict import StateError, record, versions

RUN_FORMAT = "rinchess-run"
RUN_VERSIONS = (1, 2)
"""See ``PopulationConfig.record_version``."""
EVALUATED_VERSION = 3
"""That of a run with an evaluation, so that earlier programs cannot go on without it."""


def new_branch() -> str:
    """Return a name for one directory of a run."""
    return f"b{secrets.token_hex(6)}"


def identity_document(
    config: PopulationConfig,
    kind: str,
    *,
    receipt: dict[str, Any] | None = None,
    evaluation: RunEvaluation | None = None,
) -> dict[str, Any]:
    """Return the content of ``run.json``. Without an evaluation, it is as it always was."""
    extra = {} if evaluation is None else {"evaluation": evaluation.to_record()}
    return {
        **extra,
        "format": RUN_FORMAT,
        "version": config.record_version if evaluation is None else EVALUATED_VERSION,
        "run": config.run,
        "branch": new_branch(),
        "kind": kind,
        "configuration": config.to_record(),
        "configuration_sha256": config.identity(),
        "receipt": receipt,
    }


def check_identity(document: dict[str, Any]) -> PopulationConfig:
    """Return the configuration of a run. Raises ``StateError``."""
    label = "run.json"
    has_evaluation = type(document) is dict and "evaluation" in document
    record(
        document,
        label,
        **({"evaluation": dict} if has_evaluation else {}),
        **dict.fromkeys(("format", "run", "branch", "kind", "configuration_sha256"), str),
        version=int,
        configuration=dict,
        receipt=(dict, type(None)),
    )
    versions(document, label, format=RUN_FORMAT)
    if document["version"] not in (*RUN_VERSIONS, EVALUATED_VERSION):
        raise StateError(f"{label}: this program does not read version {document['version']}")
    config = PopulationConfig.from_record(document["configuration"])
    version = EVALUATED_VERSION if has_evaluation else config.record_version
    versions(document, label, version=version)
    if (config.run, config.identity()) != (document["run"], document["configuration_sha256"]):
        raise StateError("run.json contradicts itself")
    return config


def evaluation_of(document: dict[str, Any]) -> RunEvaluation | None:
    """Return the evaluation of a run, or ``None`` if it was created without one."""
    if "evaluation" not in document:
        return None
    return RunEvaluation.from_record(document["evaluation"])


def evaluated_content(evaluation: RunEvaluation | None) -> dict[str, Any]:
    """Return a part of the first event, so that a damaged ``run.json`` hides no evaluation."""
    return {} if evaluation is None else {"evaluation": evaluation.to_record()}

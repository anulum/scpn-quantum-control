# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — finite numbers in JSON records
"""Records refuse NaN and infinity where they are made, with a text that names the field."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest

from scpn_quantum_control import build_kuramoto_problem
from scpn_quantum_control.analysis import WitnessDiscoverySpec
from scpn_quantum_control.execution_memory import json_encoded_bytes
from scpn_quantum_control.phase import (
    HigherOrderKuramotoSpec,
    MonitoredKuramotoSpec,
    PTSymmetricKuramotoSpec,
    build_triadic_ring_terms,
)
from scpn_quantum_control.studio.executive import (
    ActionHandler,
    ActionRegistry,
    ExecutionPlan,
    ExecutionResult,
    ExecutiveRequest,
    GeneratedScript,
    VerbContract,
    build_generated_script,
    resolve_verb_contract,
    run_action,
)

COUPLING = np.array([[0.0, 0.4, 0.4], [0.4, 0.0, 0.4], [0.4, 0.4, 0.0]])
FREQUENCIES = np.array([-0.1, 0.0, 0.1])
TRIADS, WEIGHTS = build_triadic_ring_terms(3, weight=0.1)
NOT_FINITE = [
    pytest.param(math.nan, id="nan"),
    pytest.param(math.inf, id="infinity"),
    pytest.param(-math.inf, id="minus-infinity"),
]


class SpreadRatio(ActionHandler):
    """Divide the largest by the smallest frequency spread that a request names."""

    @property
    def verb(self) -> str:
        """The verb that this action serves."""
        return "analyse"

    def plan(self, request: ExecutiveRequest, contract: VerbContract) -> ExecutionPlan:
        """Plan the one division."""
        return ExecutionPlan(
            verb=self.verb,
            action_id=request.action_id,
            backend=contract.backends[0],
            contract=contract,
            claim_boundary="ratio of two spreads",
            steps=("divide the spreads",),
            parameters=dict(request.parameters),
        )

    def execute(self, plan: ExecutionPlan) -> ExecutionResult:
        """Return the ratio, which is infinite when the smallest spread is zero."""
        spreads = np.asarray(plan.parameters["spreads"], dtype=np.float64)
        with np.errstate(divide="ignore"):
            ratio = float(np.max(spreads) / np.min(spreads))
        return ExecutionResult("succeeded", {"ratio": ratio})

    def generate_script(self, plan: ExecutionPlan, result: ExecutionResult) -> GeneratedScript:
        """Write the division as a script."""
        spreads = plan.parameters["spreads"]
        return build_generated_script(
            filename="spread_ratio.py",
            entrypoint="spread_ratio.py",
            source=f"print(max({spreads}) / min({spreads}))\n",
        )


def _problem(metadata: Mapping[str, float]) -> object:
    return build_kuramoto_problem(COUPLING, FREQUENCIES, metadata=metadata)


def _higher_order(metadata: Mapping[str, float]) -> object:
    return HigherOrderKuramotoSpec(COUPLING, FREQUENCIES, TRIADS, WEIGHTS, metadata=metadata)


def _monitored(metadata: Mapping[str, float]) -> object:
    return MonitoredKuramotoSpec(COUPLING, FREQUENCIES, metadata=metadata)


def _pt_symmetric(metadata: Mapping[str, float]) -> object:
    gain_loss = np.array([0.1, 0.0, -0.1])
    return PTSymmetricKuramotoSpec(COUPLING, FREQUENCIES, gain_loss=gain_loss, metadata=metadata)


def _discovery(metadata: Mapping[str, float]) -> object:
    return WitnessDiscoverySpec(metadata=metadata)


@pytest.mark.parametrize("number", NOT_FINITE)
@pytest.mark.parametrize("build", [_problem, _higher_order, _monitored, _pt_symmetric, _discovery])
def test_metadata_hold_only_finite_numbers(
    build: Callable[[Mapping[str, float]], object], number: float
) -> None:
    """Accept a finite value and refuse any other in the metadata of every specification."""
    build({"temperature": 0.015})
    with pytest.raises(
        ValueError, match="^metadata must be a tree of JSON values with finite numbers$"
    ):
        build({"temperature": number})


@pytest.mark.parametrize("number", NOT_FINITE)
def test_an_executive_record_holds_only_finite_numbers(number: float) -> None:
    """Refuse the number in the plan and in the result, also below a list."""
    nested: dict[str, Any] = {"rows": [{"value": number}]}
    refusal = "must be a tree of JSON values with finite numbers$"
    contract = resolve_verb_contract("analyse")
    with pytest.raises(ValueError, match=f"^parameters {refusal}"):
        ExecutionPlan(
            verb="analyse",
            action_id="spread",
            backend=contract.backends[0],
            contract=contract,
            claim_boundary="ratio of two spreads",
            steps=("divide the spreads",),
            parameters=nested,
        )
    with pytest.raises(ValueError, match=f"^outputs {refusal}"):
        ExecutionResult("succeeded", nested)


@pytest.mark.parametrize("number", NOT_FINITE)
def test_the_size_of_a_record_is_counted_for_finite_numbers_only(number: float) -> None:
    """Count what strict JSON writes, and refuse a number that it cannot write."""
    record = {"rows": [0.5, None, True, "ß"]}
    strict = json.dumps(record, separators=(",", ":"), allow_nan=False)
    assert json_encoded_bytes(record) == len(strict)
    with pytest.raises(ValueError, match="^JSON storage holds a number that is not finite$"):
        json_encoded_bytes({"rows": [number]})


def test_outputs_that_json_cannot_carry_are_refused() -> None:
    """Refuse an object without a JSON form at the same place."""
    with pytest.raises(TypeError, match="^outputs must be JSON-serialisable$"):
        ExecutionResult("succeeded", {"matrix": COUPLING})


def test_an_infinite_result_becomes_a_sealed_failure() -> None:
    """Seal a failed record without the number, and a finite result as before."""
    registry = ActionRegistry()
    registry.register(SpreadRatio())

    def run(spreads: list[float]) -> dict[str, Any]:
        request = ExecutiveRequest("analyse", "spread", {"spreads": spreads})
        record = run_action(request, registry=registry).to_dict()
        carried: dict[str, Any] = json.loads(json.dumps(record, allow_nan=False))
        return carried

    assert run([0.5, 2.0])["result"] == {
        "status": "succeeded",
        "outputs": {"ratio": 4.0},
        "error": None,
    }
    failed = run([0.0, 2.0])["result"]
    assert (failed["status"], failed["outputs"]) == ("failed", {})
    assert failed["error"].endswith("outputs must be a tree of JSON values with finite numbers")

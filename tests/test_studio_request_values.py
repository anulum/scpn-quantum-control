# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Tests for the Studio readers of request values
"""The readers accept what an action can compute and name the field of anything else."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from scpn_quantum_control.studio.executive_cli import (
        EXIT_REQUEST_ERROR,
        run,
    )
    from scpn_quantum_control.studio.request_values import (
        bounded_integer,
        oscillator_network,
        real_number,
        real_numbers,
        script_slug,
    )
else:
    pytest.importorskip("scpn_studio_platform", reason="studio extra not installed")
    from scpn_quantum_control.studio.executive_cli import (
        EXIT_REQUEST_ERROR,
        run,
    )
    from scpn_quantum_control.studio.request_values import (
        bounded_integer,
        oscillator_network,
        real_number,
        real_numbers,
        script_slug,
    )

#: JSON has integers of any length; no double-precision number holds this one.
BEYOND_FLOAT = 10**400
PAIR = [[0.0, 0.5], [0.5, 0.0]]


@pytest.mark.parametrize(("value", "number"), [(2, 2.0), (-0.25, -0.25), (0, 0.0), (1e308, 1e308)])
def test_a_finite_number_is_returned_as_a_float(value: float, number: float) -> None:
    """Integers become floats; floats stay as they are."""
    read = real_number("v", value)
    assert read == number
    assert type(read) is float


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (True, "must be a real number"),
        ("1", "must be a real number"),
        (None, "must be a real number"),
        ([1.0], "must be a real number"),
        (float("nan"), "must be finite"),
        (float("inf"), "must be finite"),
        (float("-inf"), "must be finite"),
        (BEYOND_FLOAT, "must fit into a double-precision number"),
        (-BEYOND_FLOAT, "must fit into a double-precision number"),
    ],
)
def test_a_value_that_is_no_finite_number_is_refused_with_its_name(
    value: object, reason: str
) -> None:
    """The message names the field and the reason."""
    with pytest.raises(ValueError, match=f"^dt {reason}$"):
        real_number("dt", value)


def test_an_integer_is_accepted_up_to_both_bounds() -> None:
    """The bounds belong to the admitted range, and the smallest one is 1 unless given."""
    assert [bounded_integer("n", value, maximum=3) for value in (1, 2, 3)] == [1, 2, 3]
    assert bounded_integer("n", 0, minimum=0, maximum=0) == 0


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (0, "must be between 1 and 3"),
        (4, "must be between 1 and 3"),
        (True, "must be an integer"),
        ("two", "must be an integer"),
        (1.0, "must be an integer"),
        (None, "must be an integer"),
    ],
)
def test_an_integer_outside_the_bounds_or_of_another_type_is_refused(
    value: object, reason: str
) -> None:
    """A Boolean is no count, although Python treats it as an integer."""
    with pytest.raises(ValueError, match=f"^shots {reason}$"):
        bounded_integer("shots", value, maximum=3)


def test_a_sequence_of_numbers_keeps_its_order() -> None:
    """A list from JSON and a tuple from Python are read alike."""
    assert real_numbers("phases", [3, 1.5]) == real_numbers("phases", (3, 1.5)) == [3.0, 1.5]
    assert real_numbers("phases", []) == []


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("12", "phases must be a sequence of real numbers"),
        (b"12", "phases must be a sequence of real numbers"),
        (1.0, "phases must be a sequence of real numbers"),
        (None, "phases must be a sequence of real numbers"),
        ([1.0, "x"], "phases entry must be a real number"),
        ([True], "phases entry must be a real number"),
        ([0.0, float("nan")], "phases entry must be finite"),
    ],
)
def test_anything_but_a_sequence_of_numbers_is_refused(value: object, reason: str) -> None:
    """Text is a sequence in Python, but its characters are no numbers."""
    with pytest.raises(ValueError, match=f"^{reason}$"):
        real_numbers("phases", value)


def test_a_symmetric_network_is_read_with_its_frequencies() -> None:
    """Integers in the request become floats in both results, up to the largest network."""
    coupling, omega = oscillator_network(
        {"K_nm": [[0, 1, 2], [1, 0, 3], [2, 3, 0]], "omega": [1, 2, 3]}, maximum_nodes=3
    )
    assert coupling == [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]]
    assert omega == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("parameters", "reason"),
    [
        ({}, "K_nm must be a square list of rows"),
        ({"K_nm": "matrix"}, "K_nm must be a square list of rows"),
        ({"K_nm": [[0.0]]}, "K_nm must have between 2 and 3 nodes"),
        ({"K_nm": [[0.0] * 4] * 4}, "K_nm must have between 2 and 3 nodes"),
        ({"K_nm": [1.0, [0.0, 1.0]]}, "K_nm row must be a sequence of real numbers"),
        ({"K_nm": [[0.0, "x"], ["x", 0.0]]}, "K_nm row entry must be a real number"),
        ({"K_nm": [[0.0, 1.0], [1.0, 0.0, 0.0]]}, "K_nm must be square"),
        ({"K_nm": [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]}, "K_nm must be square"),
        ({"K_nm": [[0.0, 1.0], [1.0, 0.5]]}, "K_nm diagonal must be zero"),
        ({"K_nm": [[0.0, 1.0], [2.0, 0.0]]}, "K_nm must be symmetric"),
        ({"K_nm": [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}, "K_nm must be symmetric"),
        ({"K_nm": PAIR}, "omega must be a sequence of real numbers"),
        ({"K_nm": PAIR, "omega": [0.1, True]}, "omega entry must be a real number"),
        ({"K_nm": PAIR, "omega": [0.1]}, "omega length must match the number of nodes"),
        ({"K_nm": PAIR, "omega": [0.1] * 3}, "omega length must match the number of nodes"),
    ],
)
def test_a_malformed_network_is_refused(parameters: dict[str, Any], reason: str) -> None:
    """Shape, size, diagonal, symmetry and the number of frequencies are checked."""
    with pytest.raises(ValueError, match=f"^{reason}$"):
        oscillator_network(parameters, maximum_nodes=3)


@pytest.mark.parametrize(
    ("action_id", "slug"),
    [("simulate-3node.v1", "simulate_3node_v1"), ("-a-", "a"), ("!!!", "action"), ("", "action")],
)
def test_the_file_name_of_a_script_holds_letters_digits_and_underscores(
    action_id: str, slug: str
) -> None:
    """An identifier without any letter or digit still gives a name."""
    assert script_slug(action_id) == slug


@pytest.mark.parametrize(
    ("verb", "parameters", "field"),
    [
        (
            "analyse",
            {"phases": [0.1, BEYOND_FLOAT], "thresholds": [0.1, 0.5], "reference_scale": 0.2},
            "phases entry",
        ),
        (
            "benchmark",
            {"K_nm": PAIR, "omega": [0.1, BEYOND_FLOAT]},
            "omega entry",
        ),
        (
            "compile",
            {"K_nm": PAIR, "omega": [0.1, 0.2], "time": BEYOND_FLOAT},
            "time",
        ),
        (
            "differentiate",
            {
                "inputs": [["x", BEYOND_FLOAT]],
                "operations": [{"op": "sin", "inputs": ["x"], "into": "y"}],
                "output": "y",
            },
            "input 'x'",
        ),
        (
            "mitigate",
            {"noise_scales": [1, BEYOND_FLOAT], "expectation_values": [0.1, 0.2]},
            "noise_scales entry",
        ),
        (
            "simulate",
            {"K_nm": [[0, BEYOND_FLOAT], [BEYOND_FLOAT, 0]], "omega": [0.1, 0.2]},
            "K_nm row entry",
        ),
    ],
)
def test_every_action_refuses_an_integer_that_no_float_can_hold(
    verb: str, parameters: dict[str, Any], field: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command ends with the status of a refused request and names the field."""
    status = run([verb, "--action-id", "large", "--params", json.dumps(parameters)])
    streams = capsys.readouterr()
    assert status == EXIT_REQUEST_ERROR
    assert streams.out == ""
    assert streams.err == (
        f"scpn-studio-run: error: {field} must fit into a double-precision number\n"
    )

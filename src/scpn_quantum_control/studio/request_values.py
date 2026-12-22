# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio readers for the values of an execution request
"""Read the values of an execution request.

The parameters of a request come from a JSON document that a caller wrote. A
number in it can be missing, a Boolean, text, infinite, or an integer that no
float can hold. Each reader returns a checked value or raises :class:`ValueError`
with the name of the field, which the caller of an action sees as a refused
request.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def real_number(name: str, value: object) -> float:
    """Return a finite real number.

    Parameters
    ----------
    name
        Name of the field in the error message.
    value
        Value from the request.

    Returns
    -------
    float
        The number.

    Raises
    ------
    ValueError
        If the value is no real number, is not finite, or is an integer beyond
        the range of a float.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must fit into a double-precision number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def bounded_integer(name: str, value: object, *, minimum: int = 1, maximum: int) -> int:
    """Return an integer within inclusive bounds.

    Parameters
    ----------
    name
        Name of the field in the error message.
    value
        Value from the request.
    minimum
        Smallest admitted integer.
    maximum
        Largest admitted integer.

    Returns
    -------
    int
        The integer.

    Raises
    ------
    ValueError
        If the value is no integer or lies outside the bounds.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def real_numbers(name: str, value: object) -> list[float]:
    """Return a list of finite real numbers.

    Parameters
    ----------
    name
        Name of the field in the error message.
    value
        Value from the request.

    Returns
    -------
    list of float
        The numbers in their order.

    Raises
    ------
    ValueError
        If the value is no sequence, or an entry is no finite real number.

    """
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of real numbers")
    return [real_number(f"{name} entry", entry) for entry in value]


def oscillator_network(
    parameters: Mapping[str, Any], *, maximum_nodes: int
) -> tuple[list[list[float]], list[float]]:
    """Return the couplings and natural frequencies of a Kuramoto network.

    Parameters
    ----------
    parameters
        Parameters of the request with ``K_nm`` and ``omega``.
    maximum_nodes
        Largest number of nodes that the action admits.

    Returns
    -------
    tuple of list
        The symmetric coupling matrix with a zero diagonal, and one frequency
        for each node.

    Raises
    ------
    ValueError
        If the matrix is not square, symmetric and free of self-coupling, has
        fewer than two or more than ``maximum_nodes`` nodes, or the frequencies
        do not match it.

    """
    value = parameters.get("K_nm")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("K_nm must be a square list of rows")
    size = len(value)
    if not 2 <= size <= maximum_nodes:
        raise ValueError(f"K_nm must have between 2 and {maximum_nodes} nodes")
    coupling = [real_numbers("K_nm row", row) for row in value]
    if any(len(row) != size for row in coupling):
        raise ValueError("K_nm must be square")
    if any(coupling[node][node] != 0.0 for node in range(size)):
        raise ValueError("K_nm diagonal must be zero")
    if any(coupling[i][j] != coupling[j][i] for i in range(size) for j in range(i)):
        raise ValueError("K_nm must be symmetric")
    omega = real_numbers("omega", parameters.get("omega"))
    if len(omega) != size:
        raise ValueError("omega length must match the number of nodes")
    return coupling, omega


def script_slug(action_id: str) -> str:
    """Return the part of a script's file name that identifies its action.

    Parameters
    ----------
    action_id
        Identifier of the action.

    Returns
    -------
    str
        The identifier with an underscore for each character that is no letter
        or digit, or ``action`` when none is left.

    """
    slug = "".join(char if char.isalnum() else "_" for char in action_id).strip("_")
    return slug or "action"


__all__ = [
    "bounded_integer",
    "oscillator_network",
    "real_number",
    "real_numbers",
    "script_slug",
]

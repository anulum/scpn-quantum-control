# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Ordered derivative parameter snapshots and validation
"""Bind ordered derivative metadata before any user callback."""

from __future__ import annotations

from collections.abc import Sequence

from ..differentiable_parameter_contracts import Parameter


def snapshot_parameters(
    parameters: object, *, width: int | None = None
) -> tuple[Parameter, ...] | None:
    """Check order, identity and optional width while retaining frozen flags.

    Omitted metadata keeps the native default. The scalar gradient supplier
    checks width itself when it normalises the incoming numeric array.
    """
    if parameters is None:
        return None
    if not isinstance(parameters, Sequence) or isinstance(parameters, (str, bytes, bytearray)):
        raise ValueError("parameters must be an ordered sequence of Parameter entries")
    snapshot = tuple(parameters)
    if width is not None and len(snapshot) != width:
        raise ValueError(f"parameters must contain {width} entries")
    if any(not isinstance(entry, Parameter) for entry in snapshot):
        raise ValueError("parameters must contain Parameter entries")
    if len({entry.name for entry in snapshot}) != len(snapshot):
        raise ValueError("parameter names must be unique")
    return snapshot

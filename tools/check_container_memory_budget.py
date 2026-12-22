# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Live container memory admission check
"""Check default dense admission inside an externally memory-limited container.

Run after installing the real package/dependencies. The caller supplies the
Docker memory limit in bytes; this command never creates a container, changes
its limits or allocates the estimated buffers. Exit zero prints JSON evidence;
an invalid limit, override or failed admission invariant exits nonzero.
The hosted container run is the qualifying one; a limited control group of a
development machine shows the same program at work, not the container.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

from scpn_quantum_control.dense_budget import (
    DEFAULT_DENSE_BUDGET_ENV,
    DEFAULT_DENSE_RAM_FRACTION,
    DenseAllocationError,
    cgroup_headroom_bytes,
    dense_budget_bytes,
    dense_object_bytes,
    require_dense_allocation,
)


@dataclass(frozen=True)
class Readings:
    """What the installed package reports inside a container.

    Parameters
    ----------
    limit_bytes
        Memory limit that the container was started with.
    cgroup_headroom_bytes
        Memory its control groups still allow, or ``None`` when none is limited.
    default_budget_bytes
        Budget for dense arrays without any override.
    small_admitted
        Whether an array of two bytes is admitted.
    above_limit_admitted
        Whether an array larger than the limit is admitted.

    """

    limit_bytes: int
    cgroup_headroom_bytes: int | None
    default_budget_bytes: int
    small_admitted: bool
    above_limit_admitted: bool

    def fault(self) -> str | None:
        """Return the first property that does not hold, or ``None``."""
        headroom = self.cgroup_headroom_bytes
        if headroom is None or not 0 < headroom <= self.limit_bytes:
            return "no positive cgroup headroom within the declared limit"
        if not 0 < self.default_budget_bytes <= int(self.limit_bytes * DEFAULT_DENSE_RAM_FRACTION):
            return "default budget is outside the container admission bound"
        if not self.small_admitted:
            return "a dense allocation of two bytes was refused"
        if self.above_limit_admitted:
            return "above-limit dense allocation was admitted"
        return None


def admitted(n_qubits: int) -> bool:
    """Tell whether the default budget admits a byte vector over this many qubits."""
    try:
        require_dense_allocation(n_qubits, rank=1, dtype="uint8")
    except DenseAllocationError:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    """Verify live memory admission and print byte-denominated evidence.

    Parameters
    ----------
    argv
        CLI arguments, or ``None`` to read the process arguments. Requires
        ``--limit-bytes`` matching the container's externally configured limit.

    Returns
    -------
    int
        Zero after all checks pass. Argument errors exit with status two.

    Raises
    ------
    RuntimeError
        An override masks the default, no positive finite cgroup allowance is
        visible, the budget exceeds the declared bound, or admission is wrong.

    Notes
    -----
    Readings are separate snapshots, not reservations. This checks admission,
    not total RSS, hidden namespace ancestors or immunity from concurrent OOM.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-bytes", type=int, required=True)
    args = parser.parse_args(argv)
    limit: int = args.limit_bytes
    if not 1024**2 <= limit <= 8 * 1024**3:
        parser.error("limit must be between 1 MiB and 8 GiB")
    if DEFAULT_DENSE_BUDGET_ENV in os.environ:
        raise RuntimeError("an environment override masks the default budget")
    qubits = limit.bit_length()
    readings = Readings(
        limit_bytes=limit,
        cgroup_headroom_bytes=cgroup_headroom_bytes(),
        default_budget_bytes=dense_budget_bytes(),
        small_admitted=admitted(1),
        above_limit_admitted=admitted(qubits),
    )
    fault = readings.fault()
    if fault is not None:
        raise RuntimeError(fault)
    evidence = {
        "limit_bytes": limit,
        "cgroup_headroom_bytes": readings.cgroup_headroom_bytes,
        "default_budget_bytes": readings.default_budget_bytes,
        "small_admitted_bytes": dense_object_bytes(1, rank=1, dtype="uint8"),
        "refused_bytes": dense_object_bytes(qubits, rank=1, dtype="uint8"),
    }
    print(json.dumps(evidence, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the provenance a quantum-advantage result records
"""The provenance defaults of a quantum-advantage result, read in processes of their own."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

from _script_process import REPOSITORY, run_program, run_script

from scpn_quantum_control._source_checkout import source_commit

RECORD = """import json

from scpn_quantum_control.benchmarks.quantum_advantage import AdvantageResult

result = AdvantageResult(n_qubits=2, t_classical_ms=1.0, t_quantum_ms=2.0)
print(json.dumps([result.command, result.git_commit, result.dependency]))
"""


def test_a_result_records_its_command_commit_and_dependencies(tmp_path: Path) -> None:
    """A result made by a script names the script, this checkout and the installed versions."""
    script = tmp_path / "record.py"
    script.write_text(RECORD, encoding="utf-8")
    done = run_script(script, "--size", "2")

    assert done.returncode == 0, done.stderr
    command, commit, dependencies = json.loads(done.stdout)
    assert command == f"{script} --size 2"
    module = REPOSITORY / "src/scpn_quantum_control/benchmarks/quantum_advantage.py"
    assert commit == source_commit(module)
    assert {name: dependencies[name] for name in ("numpy", "scipy", "qiskit")} == {
        name: version(name) for name in ("numpy", "scipy", "qiskit")
    }


def test_a_result_of_an_interactive_session_names_the_interpreter() -> None:
    """An interactive session has no command line; the record must still not be empty."""
    done = run_program(RECORD)

    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)[0] == "python"

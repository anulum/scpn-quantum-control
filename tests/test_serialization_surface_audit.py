# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Serialization surface audit tests
"""Tests for unsafe deserialisation surface auditing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.audit_serialization_surface import (
    RECORDED_LENIENT_JSON_WRITERS,
    candidate_files,
    findings_to_json,
    main,
    scan_text,
)

ROOT = Path(__file__).resolve().parents[1]


def test_serialization_audit_flags_qpy_load() -> None:
    """A raw QPY load is flagged."""
    findings = scan_text(
        Path("scripts/load_qpy.py"),
        "from qiskit import qpy\nqpy.load(handle)\n",
    )

    assert findings[0].symbol == "qiskit.qpy.load"


def test_serialization_audit_allows_reviewed_qpy_wrapper_only() -> None:
    """Only the reviewed QPY wrapper is allowed."""
    reviewed_findings = scan_text(
        Path("src/scpn_quantum_control/hardware/hal_qiskit.py"),
        "from qiskit import qpy\n"
        "def _reviewed_qpy_load_circuits(data):\n"
        "    return qpy.load(data)\n",
    )
    unreviewed_findings = scan_text(
        Path("src/scpn_quantum_control/hardware/hal_qiskit.py"),
        "from qiskit import qpy\ndef _other_loader(data):\n    return qpy.load(data)\n",
    )

    assert reviewed_findings == ()
    assert unreviewed_findings[0].symbol == "qiskit.qpy.load"


def test_serialization_audit_flags_pickle_loads() -> None:
    """pickle.loads is flagged."""
    findings = scan_text(
        Path("src/example.py"),
        "import pickle as p\np.loads(payload)\n",
    )

    assert findings[0].symbol == "pickle.loads"


def test_serialization_audit_flags_np_load_allow_pickle_true() -> None:
    """A NumPy load that allows pickles is flagged."""
    findings = scan_text(
        Path("scripts/example.py"),
        "import numpy as np\nnp.load(path, allow_pickle=True)\n",
    )

    assert findings[0].symbol == "numpy.load"
    assert "allow_pickle=True" in findings[0].reason


def test_serialization_audit_allows_default_np_load_and_json() -> None:
    """Default NumPy loads and JSON are allowed."""
    findings = scan_text(
        Path("scripts/example.py"),
        "import json\nimport numpy as np\njson.load(handle)\nnp.load(path)\n",
    )

    assert findings == ()


def test_serialization_audit_candidate_files_scans_default_roots(tmp_path: Path) -> None:
    """The default roots are scanned and documentation is not."""
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "module.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "docs" / "conf.py").write_text("print('not default')\n", encoding="utf-8")

    files = candidate_files(tmp_path)

    assert Path("src/module.py") in files
    assert Path("docs/conf.py") not in files


def test_serialization_audit_json_output_is_deterministic() -> None:
    """The JSON output is ordered and has fixed keys."""
    findings = scan_text(Path("scripts/example.py"), "import joblib\njoblib.load(path)\n")

    decoded = json.loads(findings_to_json(findings))

    assert decoded[0]["symbol"] == "joblib.load"
    assert sorted(decoded[0]) == ["column", "line", "path", "reason", "symbol"]


def test_serialization_audit_cli_returns_nonzero_on_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command fails on findings and names them."""
    fixture = tmp_path / "unsafe.py"
    fixture.write_text("import marshal\nmarshal.loads(payload)\n", encoding="utf-8")

    assert main(["--project-root", str(tmp_path), "--input", str(fixture)]) == 1
    assert "marshal.loads" in capsys.readouterr().out


def test_serialization_audit_cli_returns_zero_on_safe_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command passes on a safe file."""
    fixture = tmp_path / "safe.py"
    fixture.write_text("import json\njson.load(handle)\n", encoding="utf-8")

    assert main(["--project-root", str(tmp_path), "--input", str(fixture)]) == 0
    assert "no unsafe" in capsys.readouterr().out


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("import json\njson.dumps(row)\n", id="dumps"),
        pytest.param("import json as j\nj.dump(row, handle)\n", id="renamed-module"),
        pytest.param("from json import dumps\ndumps(row)\n", id="imported-function"),
        pytest.param("import json\njson.dumps(row, allow_nan=True)\n", id="nan-allowed"),
        pytest.param("import json\njson.dumps(row, allow_nan=strict)\n", id="unknown-value"),
        pytest.param("import json\njson.dumps(row, **options)\n", id="unknown-options"),
    ],
)
def test_a_package_module_writes_json_without_nan(source: str) -> None:
    """Flag each writer that could emit a number outside the JSON grammar."""
    (finding,) = scan_text(Path("src/scpn_quantum_control/example.py"), source)
    assert finding.symbol in {"json.dumps", "json.dump"}
    assert "allow_nan=False" in finding.reason
    assert scan_text(Path("scripts/example.py"), source) == ()


def test_a_strict_json_writer_passes() -> None:
    """Accept writers that refuse NaN, and every reader."""
    source = "import json\njson.dumps(row, allow_nan=False)\njson.loads(text)\n"
    assert scan_text(Path("src/scpn_quantum_control/example.py"), source) == ()


@pytest.mark.parametrize(("difference", "status"), [(-1, 1), (0, 0), (1, 1)])
def test_a_recorded_module_keeps_its_exact_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], difference: int, status: int
) -> None:
    """Fail when a recorded module gains a lenient writer, and when it has lost one."""
    name, recorded = next(iter(RECORDED_LENIENT_JSON_WRITERS.items()))
    module, writers = tmp_path / name, recorded + difference
    module.parent.mkdir(parents=True)
    module.write_text("import json\n" + "json.dumps(row)\n" * writers, encoding="utf-8")

    assert main(["--project-root", str(tmp_path)]) == status
    told = f"{writers} JSON writers lack allow_nan=False and {recorded} are recorded."
    assert (told in capsys.readouterr().out) is bool(status)


def test_the_record_matches_the_modules_of_this_repository() -> None:
    """Hold each recorded number against the module that it names."""
    for path in RECORDED_LENIENT_JSON_WRITERS:
        assert main(["--project-root", str(ROOT), "--input", str(ROOT / path)]) == 0


def test_serialization_audit_flags_weights_only_false() -> None:
    """A torch load without weights_only is flagged."""
    findings = scan_text(
        Path("scripts/replay.py"),
        "import torch\ntorch.load(path, weights_only=False)\n",
    )

    assert findings[0].symbol == "load(weights_only=False)"
    assert "digest-gated" in findings[0].reason


def test_serialization_audit_allows_digest_gated_torch_load_wrapper_only() -> None:
    """Only the digest-gated torch load wrapper is allowed."""
    gated_findings = scan_text(
        Path("src/scpn_quantum_control/phase/torch_aot_autograd_export.py"),
        "def _torch_load_graph(torch_module, path, *, expected_sha256):\n"
        "    return torch_module.load(path, weights_only=False)\n",
    )
    ungated_findings = scan_text(
        Path("src/scpn_quantum_control/phase/torch_aot_autograd_export.py"),
        "def _other_loader(torch_module, path):\n"
        "    return torch_module.load(path, weights_only=False)\n",
    )

    assert gated_findings == ()
    assert ungated_findings[0].symbol == "load(weights_only=False)"


def test_serialization_audit_allows_weights_only_true_and_absent() -> None:
    """A weights-only or absent torch load is allowed."""
    findings = scan_text(
        Path("scripts/replay.py"),
        "import torch\ntorch.load(path, weights_only=True)\njson.load(handle)\n",
    )

    assert findings == ()

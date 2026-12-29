# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — generated document rollover tests
"""Exercise UTC boundaries on disk and through the temporary comparison path."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from _reduced_environment import python_without
from _script_process import REPOSITORY, run_module, run_script

from scpn_quantum_control._generated_year import generated_text

_BEFORE = datetime.fromisoformat("2026-12-31T23:59:59Z")
_AFTER = datetime.fromisoformat("2027-01-01T00:00:00Z")


@pytest.mark.parametrize(
    "mark,dash,owner", [("©", "–", "Šotek"), ("©", "-", "Sotek"), ("(c)", "-", "Sotek")]
)
def test_generated_text_rollover(tmp_path: Path, mark: str, dash: str, owner: str) -> None:
    """Preserve unchanged content and distinguish body dates from ownership."""
    path = tmp_path / "document.md"

    def document(year: int) -> str:
        return (
            f"<!-- {mark} Concepts 1996{dash}{year} Miroslav {owner}. All rights reserved. -->\n"
            f"<!-- {mark} Code 2020{dash}{year} Miroslav {owner}. All rights reserved. -->\n"
            "Experiment 2026.\n"
        )

    old, new = document(2026), document(2027)
    assert generated_text(path, old, now=_BEFORE) == old
    assert generated_text(path, old, now=_AFTER) == new
    assert (
        generated_text(path, old, now=datetime.fromisoformat("2027-01-01T00:59:59+01:00")) == old
    )
    path.write_text(old, encoding="utf-8")
    assert generated_text(path, old, now=_AFTER) == old
    assert generated_text(path, old + "changed", now=_AFTER) == new + "changed"
    assert path.read_text(encoding="utf-8") == old
    path.write_text(new, encoding="utf-8")
    assert generated_text(path, old, now=datetime.fromisoformat("2030-01-01T00:00:00Z")) == new
    assert generated_text(path, old, now=_BEFORE) == old
    assert generated_text(path, "plain", now=_AFTER) == "plain"
    with pytest.raises(ValueError, match="aware"):
        generated_text(path, old, now=_BEFORE.replace(tzinfo=None))
    with pytest.raises(ValueError, match="predates"):
        generated_text(path, old, now=_BEFORE.replace(year=2025))
    with pytest.raises(ValueError, match="paired"):
        generated_text(path, old.replace("2026", "2027", 1), now=_AFTER)
    with pytest.raises(ValueError, match="regular"):
        generated_text(tmp_path, old, now=_AFTER)


_CONSTRAINTS = """
import json, sys
from scpn_quantum_control.codegen import pulse_to_vivado_hls, write_bundle
bundle = pulse_to_vivado_hls([0.0, 0.5], 100e6, "zu3eg")
write_bundle(bundle, sys.argv[1])
print(json.dumps(bundle.constraints_xdc))
"""


def test_generated_constraints_equal_their_file_on_both_sides_of_midnight(tmp_path: Path) -> None:
    """The constraints of a new bundle carry the current year, in memory and on disk."""
    program = tmp_path / "program.py"
    program.write_text(_CONSTRAINTS, encoding="utf-8")
    texts = {}
    for epoch, year in (("1798761599", "2026"), ("1798761600", "2027")):
        out = tmp_path / year
        done = run_script(program, out, env={**os.environ, "SOURCE_DATE_EPOCH": epoch})
        assert done.returncode == 0, done.stderr
        texts[year] = json.loads(done.stdout)
        assert (out / "pulse_constraints.xdc").read_text(encoding="utf-8") == texts[year]
        assert texts[year].count(f"–{year} Miroslav") == 2
    assert texts["2026"].replace("–2026 ", "–2027 ") == texts["2027"]


@pytest.mark.parametrize("epoch", ["1798761599", "1798761600", None])
@pytest.mark.parametrize(
    "module",
    [
        "scpn_quantum_control.gradient_plan_explanation_artifact",
        "scpn_quantum_control.differentiable_transform_support_matrix_artifact",
        "scripts.compare_stable_core_capability_matrix",
    ],
)
def test_committed_checks_across_midnight(module: str, epoch: str | None) -> None:
    """Compare the real committed pairs on both sides of midnight UTC and by the clock."""
    env = {name: value for name, value in os.environ.items() if name != "SOURCE_DATE_EPOCH"}
    if epoch is not None:
        env["SOURCE_DATE_EPOCH"] = epoch
    options = ["--json"] if module.startswith("scripts.") else ["--check"]
    result = run_module(module, *options, env=env)
    assert result.returncode == 0, (result.stdout, result.stderr)


@pytest.mark.parametrize("epoch", ["", " 0", "-1", "+1", "1.5", "２０２７", "9" * 25])
def test_invalid_build_time(epoch: str) -> None:
    """An invalid override must fail rather than silently use the wall clock."""
    result = run_module(
        "scripts.compare_stable_core_capability_matrix",
        env={**os.environ, "SOURCE_DATE_EPOCH": epoch},
    )
    assert result.returncode != 0
    assert "ValueError: SOURCE_DATE_EPOCH" in result.stderr


def test_real_escaped_audit_keeps_or_updates_both_years() -> None:
    """Retain JSON escaping and all unrelated bytes across UTC rollover."""
    source = (
        Path(__file__).resolve().parents[1]
        / "data/differentiable_phase_qnode"
        / "enzyme_mlir_maturity_audit_20260616.json"
    )
    original = source.read_bytes()
    text = original.decode("utf-8")
    instant = datetime.fromtimestamp(1798761600, UTC)
    assert generated_text(source, text, now=instant).encode() == original
    changed = text.replace('"case_count": 11', '"case_count": 12', 1)
    assert changed != text
    expected = changed.replace(r"1996\u20132026", r"1996\u20132027", 1).replace(
        r"2020\u20132026", r"2020\u20132027", 1
    )
    assert expected.count(r"\u20132027") == 2
    assert generated_text(source, changed, now=instant).encode() == expected.encode()
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "text",
    ["new Concepts 1996 style", "new Code 2020 style", "new Concepts 1996 and Code 2020 style"],
)
def test_unknown_ownership_spelling_is_refused(tmp_path: Path, text: str) -> None:
    """An unfamiliar ownership format must never pass as an unowned document."""
    with pytest.raises(ValueError, match="paired"):
        generated_text(tmp_path / "new.md", text, now=_AFTER)


@pytest.fixture(scope="module")
def python_without_the_package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Provide an interpreter whose environment does not hold this package."""
    return python_without(tmp_path_factory.mktemp("bare") / "environment", "scpn-quantum-control")


@pytest.mark.parametrize(
    "program",
    [
        "generate_entanglement_tomography_readiness",
        "generate_layer_selective_comparator_matrix",
        "generate_multicircuit_qec_readiness",
        "generate_native_decomposition_readiness",
        "generate_vqs_alternative_readiness",
    ],
)
def test_a_checkout_runs_its_programs_without_an_installed_package(
    python_without_the_package: Path, program: str
) -> None:
    """The programs find the year helper in their own checkout, like their other imports."""
    result = run_script(
        Path("scripts") / f"{program}.py",
        "--help",
        env={**os.environ, "PYTHONPATH": str(REPOSITORY / "oscillatools" / "src")},
        python=python_without_the_package,
    )
    assert result.returncode == 0, result.stderr
    assert "--docs-dir" in result.stdout

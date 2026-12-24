# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Lazy package runtime boundaries
"""Exercise genuine package resolution failures and import publication order."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TypedDict, cast

import pytest

pytestmark = pytest.mark.framework_imports

ROOT = Path(__file__).resolve().parents[1]


class Binding(TypedDict):
    """Original object binding used to exercise a real package export."""

    name: str
    origin_module: str
    origin_attribute: str | None


class Package(TypedDict):
    """Package name and its observed public bindings."""

    module: str
    bindings: list[Binding]


class Snapshot(TypedDict):
    """Package collection in the runtime identity observation."""

    packages: list[Package]


OBSERVATION = cast(
    Snapshot,
    json.loads(
        (ROOT / "tests/fixtures/public_export_identity_snapshot.json").read_text(encoding="utf-8")
    ),
)
# Empty namespaces and the concurrently maintained Studio facade are
# exercised by the exhaustive public compatibility suite instead.
DEFERRED_PACKAGES = [
    package
    for package in OBSERVATION["packages"]
    if package["bindings"] and package["module"] != "scpn_quantum_control.studio"
]


@pytest.mark.parametrize("wire", [b"[]", b"null", b'"string"'])
def test_lazy_contract_decoder_refuses_non_object_wire(wire: bytes) -> None:
    """Resolve the real decoder and reject non-object input before schema dispatch.

    Parameters
    ----------
    wire
        Valid JSON whose top-level value cannot represent a contract record.

    """
    from scpn_quantum_control.experimental.llm_qpu.contracts import decode_contract

    with pytest.raises(ValueError, match="contract wire must be an object"):
        decode_contract(wire)


def _run_child(
    program: str, *arguments: str, source: Path, given: object, environment: dict[str, str]
) -> dict[str, object]:
    """Run a program in its own interpreter over one source tree and return its JSON answer."""
    paths = [str(source), str(ROOT / "oscillatools/src"), environment.get("PYTHONPATH", "")]
    result = subprocess.run(
        [sys.executable, "-c", program, *arguments],
        cwd=ROOT,
        env={**environment, "PYTHONPATH": os.pathsep.join(paths)},
        input=json.dumps(given),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return cast(dict[str, object], json.loads(result.stdout))


def test_failed_resolution_is_uncached_and_a_repaired_owner_can_retry(tmp_path: Path) -> None:
    """Damage the owner of one export per package on disk and repair it in the same process.

    The packages are a complete copy of the sources. The file of an owner is first absent and
    then empty, as after an interrupted installation, so the failures are those of the real
    importer. The ``accel`` package is left out: it imports its owner itself, so its exports
    cannot fail later. The child is not measured, because its copy is not the measured source.

    Parameters
    ----------
    tmp_path
        Folder of the copied sources.

    """
    copy = tmp_path / "src"
    shutil.copytree(
        ROOT / "src/scpn_quantum_control",
        copy / "scpn_quantum_control",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    program = textwrap.dedent(
        """
        import importlib
        import json
        import sys
        from pathlib import Path

        def failure(package, name):
            importlib.invalidate_caches()
            try:
                getattr(package, name)
            except (ImportError, AttributeError) as error:
                return [type(error).__name__, str(error), name in vars(package)]
            return None

        source = Path(sys.argv[1])
        answer = {}
        for package_name, bindings in json.load(sys.stdin).items():
            package = importlib.import_module(package_name)
            assert Path(package.__file__).is_relative_to(source)
            name, owner, attribute = next(row for row in bindings if row[1] not in sys.modules)
            file = source / (owner.replace(".", "/") + ".py")
            original = file.read_bytes()
            file.unlink()
            failures = [failure(package, name)]
            file.touch()
            failures.append(failure(package, name))
            file.write_bytes(original)
            importlib.invalidate_caches()
            repaired = importlib.reload(sys.modules[owner])
            value = getattr(package, name)
            assert value is getattr(repaired, attribute)
            assert vars(package)[name] is value
            answer[package_name] = [owner, attribute, failures]
        print(json.dumps(answer))
        """
    )
    deferred = {
        package["module"]: [
            (binding["name"], binding["origin_module"], binding["origin_attribute"])
            for binding in package["bindings"]
            if binding["origin_attribute"] is not None
            and (ROOT / "src" / f"{binding['origin_module'].replace('.', '/')}.py").is_file()
        ]
        for package in DEFERRED_PACKAGES
        if package["module"] != "scpn_quantum_control.accel"
    }
    unmeasured = {key: value for key, value in os.environ.items() if "COVERAGE" not in key}

    answer = _run_child(program, str(copy), source=copy, given=deferred, environment=unmeasured)

    assert list(answer) == list(deferred)
    for package_name, row in answer.items():
        owner, attribute, failures = cast(tuple[str, str, list[list[object]]], row)
        assert failures == [
            ["ModuleNotFoundError", f"No module named {owner!r}", False],
            ["AttributeError", f"module {owner!r} has no attribute {attribute!r}", False],
        ], package_name


def test_real_child_imports_preserve_same_named_object_exports() -> None:
    """Import actual colliding leaves first, then verify public object identity."""
    source = textwrap.dedent(
        """
        import importlib
        import json
        import sys
        from concurrent.futures import ThreadPoolExecutor
        from types import ModuleType

        owners = json.load(sys.stdin)
        collisions = [
            ('scpn_quantum_control', 'differentiable_api', 'scpn_quantum_control.differentiable_api'),
            ('scpn_quantum_control', 'differentiable_benchmark_report', 'scpn_quantum_control.differentiable_benchmark_report'),
            ('scpn_quantum_control.analysis', 'bkt_analysis', 'scpn_quantum_control.analysis.bkt_analysis'),
            ('scpn_quantum_control.analysis', 'dla_truncated_tn', 'scpn_quantum_control.analysis.dla_truncated_tn'),
            ('scpn_quantum_control.analysis', 'tcbo_weighted_complex', 'scpn_quantum_control.analysis.tcbo_weighted_complex'),
            ('scpn_quantum_control.applications', 'eeg_benchmark', 'scpn_quantum_control.applications.eeg_benchmark'),
            ('scpn_quantum_control.applications', 'fmo_benchmark', 'scpn_quantum_control.applications.fmo_benchmark'),
            ('scpn_quantum_control.applications', 'iter_benchmark', 'scpn_quantum_control.applications.iter_benchmark'),
            ('scpn_quantum_control.fep', 'variational_free_energy', 'scpn_quantum_control.fep.variational_free_energy'),
            ('scpn_quantum_control.gauge', 'cft_analysis', 'scpn_quantum_control.gauge.cft_analysis'),
            ('scpn_quantum_control.hardware', 'kuramoto_layout_cost', 'scpn_quantum_control.hardware.kuramoto_layout_cost'),
            ('scpn_quantum_control.identity', 'coherence_budget', 'scpn_quantum_control.identity.coherence_budget'),
            ('scpn_quantum_control.phase', 'adapt_vqe', 'scpn_quantum_control.phase.adapt_vqe'),
            ('scpn_quantum_control.phase', 'gradient_tape', 'scpn_quantum_control.phase.gradient_tape'),
            ('scpn_quantum_control.ssgf', 'quantum_outer_cycle', 'scpn_quantum_control.ssgf.quantum_outer_cycle'),
        ]
        for package_name, name, child_name in reversed(collisions):
            child = importlib.import_module(child_name)
            package = importlib.import_module(package_name)
            origin_name, attribute = owners[f'{package_name}.{name}']
            expected = getattr(importlib.import_module(origin_name), attribute)
            assert isinstance(child, ModuleType)
            assert getattr(package, name) is expected, (package_name, name)
            assert vars(package)[name] is expected
            assert importlib.import_module(child_name) is child
            assert package.__spec__.name == package_name
            sentinel = object()
            setattr(package, name, sentinel)
            assert getattr(package, name) is sentinel
            setattr(package, name, expected)
            setattr(package, name, importlib.import_module('json'))
            assert getattr(package, name) is importlib.import_module('json')
            setattr(package, name, child)
            assert getattr(package, name) is expected

        package = importlib.import_module('scpn_quantum_control.compiler')
        with ThreadPoolExecutor(max_workers=4) as pool:
            exports = list(pool.map(lambda _: package.MLIRCompileConfig, range(12)))
        assert all(value is exports[0] for value in exports)
        assert exports[0] is importlib.import_module('scpn_quantum_control.compiler.mlir').MLIRCompileConfig
        print(json.dumps({'collisions': len(collisions), 'concurrent_accesses': len(exports)}))
        """
    )
    owners = {
        f"{package['module']}.{binding['name']}": (
            binding["origin_module"],
            binding["origin_attribute"],
        )
        for package in DEFERRED_PACKAGES
        for binding in package["bindings"]
    }

    answer = _run_child(source, source=ROOT / "src", given=owners, environment=dict(os.environ))

    assert answer == {"collisions": 15, "concurrent_accesses": 12}

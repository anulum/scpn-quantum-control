# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the tier-benchmark measurement core
"""Tests for ``accel.tier_benchmark``: statistics, provenance, and artefacts.

The module is benchmark instrumentation, so the tests pin the deterministic
contract: percentile reduction over a known sample list, warm-up discard and
repeat collection, per-(operation, backend) row construction including the
explicit unavailable path, every provenance helper's success and failure
branch, and the schema / digest shape of the assembled artefact and manifest.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from oscillatools.accel import tier_benchmark as tb

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_compute_stats_orders_percentiles_and_throughput() -> None:
    """Statistics order the percentiles and report the extremes."""
    stats = tb.compute_stats([5.0, 1.0, 3.0, 2.0, 4.0])
    assert stats.min_us == 1.0
    assert stats.max_us == 5.0
    assert stats.p50_us <= stats.p95_us <= stats.p99_us
    assert stats.mean_us == pytest.approx(3.0)
    assert stats.throughput_ops_s == pytest.approx(1.0e6 / 3.0)
    assert stats.samples == 5


def test_compute_stats_rejects_empty_samples() -> None:
    """An empty sample list is refused."""
    with pytest.raises(ValueError, match="empty sample list"):
        tb.compute_stats([])


def test_compute_stats_zero_mean_gives_zero_throughput() -> None:
    """A zero mean gives zero throughput."""
    stats = tb.compute_stats([0.0, 0.0])
    assert stats.throughput_ops_s == 0.0


def test_tier_stats_to_dict_round_trips_fields() -> None:
    """Statistics convert to a dict with every field."""
    stats = tb.compute_stats([1.0, 2.0, 3.0])
    payload = stats.to_dict()
    assert payload["min_us"] == 1.0
    assert payload["max_us"] == 3.0
    assert set(payload) == {
        "p50_us",
        "p95_us",
        "p99_us",
        "mean_us",
        "min_us",
        "max_us",
        "throughput_ops_s",
        "samples",
    }


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def test_measure_discards_warmup_then_collects_repeats() -> None:
    """Measuring runs the warm-up, then the repeats."""
    calls: list[int] = []
    tb.measure(lambda: calls.append(1), warmup=3, repeats=5, inner=2)
    # 3 warm-up calls + 5 repeats * 2 inner = 13 invocations.
    assert len(calls) == 3 + 5 * 2


@pytest.mark.parametrize(
    ("warmup", "repeats", "inner"),
    [(-1, 5, 1), (0, 0, 1), (0, 5, 0)],
)
def test_measure_rejects_degenerate_parameters(warmup: int, repeats: int, inner: int) -> None:
    """Degenerate measurement parameters are refused."""
    with pytest.raises(ValueError, match="warmup >= 0"):
        tb.measure(lambda: None, warmup=warmup, repeats=repeats, inner=inner)


def test_measure_returns_positive_statistics() -> None:
    """Measuring returns non-negative statistics over the repeats."""
    stats = tb.measure(lambda: sum(range(64)), warmup=1, repeats=4, inner=4)
    assert stats.mean_us >= 0.0
    assert stats.samples == 4


# ---------------------------------------------------------------------------
# Rows and primitive results
# ---------------------------------------------------------------------------


def test_measured_and_unavailable_rows_carry_expected_shape() -> None:
    """Measured and unavailable rows convert to their documented shapes."""
    stats = tb.compute_stats([1.0, 2.0])
    measured = tb.measured_row("rust", stats)
    absent = tb.unavailable_row("julia", "juliacall not installed")

    assert measured.to_dict() == {
        "backend": "rust",
        "status": tb.STATUS_MEASURED,
        "stats": stats.to_dict(),
        "reason": None,
    }
    assert absent.to_dict() == {
        "backend": "julia",
        "status": tb.STATUS_UNAVAILABLE,
        "stats": None,
        "reason": "juliacall not installed",
    }


def test_primitive_result_picks_lowest_p50_backend() -> None:
    """The fastest backend is the one with the lowest median."""
    fast = tb.measured_row("rust", tb.compute_stats([1.0, 1.0]))
    slow = tb.measured_row("python", tb.compute_stats([9.0, 9.0]))
    result = tb.PrimitiveResult(
        operation="order_parameter",
        size=64,
        rows=(fast, slow, tb.unavailable_row("julia", "excluded")),
        parity_max_abs_diff=1e-15,
        extra={"cost_class": "scalar"},
    )
    assert result.fastest_backend() == "rust"
    payload = result.to_dict()
    assert payload["fastest_backend"] == "rust"
    assert payload["operation"] == "order_parameter"
    assert payload["parity_max_abs_diff"] == 1e-15
    assert payload["extra"] == {"cost_class": "scalar"}
    assert len(payload["rows"]) == 3


def test_primitive_result_without_measured_rows_has_no_fastest() -> None:
    """Without measured rows there is no fastest backend."""
    result = tb.PrimitiveResult(
        operation="mean_phase",
        size=8,
        rows=(tb.unavailable_row("rust", "absent"), tb.unavailable_row("python", "absent")),
    )
    assert result.fastest_backend() is None
    assert result.to_dict()["fastest_backend"] is None


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------


def _git(folder: Path, *arguments: str) -> str:
    """Run Git with an identity of its own and return its output."""
    identity = ("-c", "user.name=Benchmark Test", "-c", "user.email=test@example.test")
    done = subprocess.run(
        ("git", *identity, *arguments), cwd=folder, capture_output=True, check=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture
def no_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return an empty folder that is the whole search path for programs."""
    tools = tmp_path / "tools"
    tools.mkdir()
    monkeypatch.setenv("PATH", str(tools))
    return tools


def test_cpu_model_reads_the_first_name_or_asks_the_platform(tmp_path: Path) -> None:
    """The model comes from the file; without one the platform names the processor."""
    cpuinfo = tmp_path / "cpuinfo"
    platform_name = platform.processor() or "unknown"
    assert tb.capture_provenance(cpuinfo=cpuinfo).cpu_model == platform_name

    cpuinfo.write_text("processor\t: 0\nflags\t: fpu\n", encoding="utf-8")
    assert tb.capture_provenance(cpuinfo=cpuinfo).cpu_model == platform_name

    cpuinfo.write_text(
        "processor\t: 0\nmodel\t\t: 85\nmodel name\t: Fast CPU @ 3: GHz\nmodel name\t: other\n",
        encoding="utf-8",
    )
    assert tb.capture_provenance(cpuinfo=cpuinfo).cpu_model == "Fast CPU @ 3: GHz"


def test_the_processors_and_the_load_are_those_of_this_process() -> None:
    """The affinity is sorted and the load has three rounded values where the system has them."""
    provenance = tb.capture_provenance()
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    assert provenance.cpu_affinity == affinity
    if hasattr(os, "getloadavg"):
        assert provenance.loadavg is not None and len(provenance.loadavg) == 3
        assert all(value == round(value, 2) >= 0.0 for value in provenance.loadavg)
    else:
        assert provenance.loadavg is None


def _install(folder: Path, distribution: str) -> None:
    """Install the metadata of ``distribution`` 0.9.1 into a folder."""
    information = folder / f"{distribution.replace('-', '_')}-0.9.1.dist-info"
    information.mkdir()
    (information / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 0.9.1\n", encoding="utf-8"
    )


def test_a_process_without_a_free_file_handle_still_records_what_it_knows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system refuses every file and program; the record says so and nothing fails."""
    resource = pytest.importorskip("resource", reason="this system has no limit of open files")
    _install(tmp_path, "juliacall")
    monkeypatch.syspath_prepend(str(tmp_path))
    full = tb.capture_provenance()
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    free = os.open(os.devnull, os.O_RDONLY)
    os.close(free)
    resource.setrlimit(resource.RLIMIT_NOFILE, (free, limits[1]))
    try:
        refused = tb.capture_provenance()
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
    assert (refused.commit, refused.rustc) == ("unknown", "absent")
    assert (full.juliacall, refused.juliacall) == ("0.9.1", "unknown")
    assert refused.cpu_model == (platform.processor() or "unknown")
    assert (refused.python, refused.numpy) == (full.python, full.numpy)
    assert refused.cpu_affinity == full.cpu_affinity


#: Number of the system call that reports the load, for each machine type.
SYSINFO = {"x86_64": 99, "aarch64": 179}


def _refuse_load_query() -> None:
    """Let the kernel refuse the load query to this thread and to its children only."""
    load, compare, answer = 0x20, 0x15, 0x06
    allow, refuse = 0x7FFF0000, 0x00050000 | errno.EPERM
    steps = (
        (load, 0, 0, 0),
        (compare, 0, 1, SYSINFO[platform.machine()]),
        (answer, 0, 0, refuse),
        (answer, 0, 0, allow),
    )
    code = ctypes.create_string_buffer(b"".join(struct.pack("=HBBI", *step) for step in steps))
    program = ctypes.create_string_buffer(struct.pack("@HP", len(steps), ctypes.addressof(code)))
    system = ctypes.CDLL(None, use_errno=True)
    for request in ((38, 1, 0, 0, 0), (22, 2, ctypes.byref(program), 0, 0)):
        if system.prctl(*request) != 0:
            raise OSError(ctypes.get_errno(), "the kernel does not accept the filter")


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine() not in SYSINFO,
    reason="needs the system call filter of Linux on a machine with a known call number",
)
def test_a_sandbox_that_refuses_the_load_query_leaves_no_load() -> None:
    """The query really fails in this thread; every other field is still recorded."""
    records: list[tb.Provenance] = []

    def capture() -> None:
        """Take the record under the filter, which ends with this thread."""
        _refuse_load_query()
        with pytest.raises(OSError):
            os.getloadavg()
        records.append(tb.capture_provenance())

    thread = threading.Thread(target=capture)
    thread.start()
    thread.join()
    (record,) = records
    assert record.loadavg is None
    assert record.commit == tb.capture_provenance().commit
    assert len(os.getloadavg()) == 3


def test_commit_is_read_only_from_the_checkout_that_tracks_the_source(tmp_path: Path) -> None:
    """A copy inside an unrelated repository never records the commit found there."""
    source = tmp_path / "module.py"
    source.write_text("", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "unrelated work")
    assert tb.capture_provenance(source=source).commit == "unknown"

    _git(tmp_path, "add", "module.py")
    _git(tmp_path, "commit", "-q", "-m", "track the module")
    assert tb.capture_provenance(source=source).commit == _git(tmp_path, "rev-parse", "HEAD")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows allows links only with a privilege")
def test_commit_of_a_linked_source_is_that_of_the_file_it_names(tmp_path: Path) -> None:
    """A link in another folder leads to the checkout that holds the file."""
    checkout, elsewhere = tmp_path / "checkout", tmp_path / "elsewhere"
    checkout.mkdir()
    elsewhere.mkdir()
    (checkout / "module.py").write_text("", encoding="utf-8")
    _git(checkout, "init", "-q")
    _git(checkout, "add", "module.py")
    _git(checkout, "commit", "-q", "-m", "track the module")
    link = elsewhere / "linked.py"
    link.symlink_to(checkout / "module.py")
    assert tb.capture_provenance(source=link).commit == _git(checkout, "rev-parse", "HEAD")


def test_commit_is_unknown_before_the_first_commit(tmp_path: Path) -> None:
    """A tracked file of a repository without commits has no commit."""
    source = tmp_path / "module.py"
    source.write_text("", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "module.py")
    assert tb.capture_provenance(source=source).commit == "unknown"


def test_commit_ignores_the_repository_of_a_running_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The variables Git sets for its hooks do not redirect the query."""
    expected = tb.capture_provenance().commit
    _git(tmp_path, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / ".git"))
    assert tb.capture_provenance().commit == expected


def test_a_machine_without_the_tools_is_recorded_as_such(no_tools: Path) -> None:
    """Without Git and Rust the commit is unknown and the compiler absent."""
    assert not list(no_tools.iterdir())
    assert tb.capture_provenance().commit == "unknown"
    assert tb.capture_provenance().rustc == "absent"


def test_a_tool_that_cannot_start_counts_as_absent(no_tools: Path) -> None:
    """The system refuses to start a damaged program; the record says it is absent."""
    for name in ("git", "rustc"):
        damaged = no_tools / name
        damaged.write_bytes(b"\x7fELF damaged")
        damaged.chmod(0o755)
    assert tb.capture_provenance().commit == "unknown"
    assert tb.capture_provenance().rustc == "absent"


@pytest.mark.skipif(shutil.which("rustc") is None, reason="needs a Rust compiler")
def test_rustc_version_is_the_line_of_the_installed_compiler() -> None:
    """The recorded compiler is the one on the search path."""
    done = subprocess.run(("rustc", "--version"), capture_output=True, check=True, text=True)
    assert tb.capture_provenance().rustc == done.stdout.strip()
    assert re.fullmatch(r"rustc \d+\.\d+\.\d+.*", done.stdout.strip())


@pytest.mark.parametrize(
    ("distribution", "field"),
    [("scpn-quantum-engine", "engine"), ("juliacall", "juliacall")],
)
def test_an_optional_package_is_recorded_with_its_installed_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, distribution: str, field: str
) -> None:
    """The version is the one of the first installation on the import path."""
    _install(tmp_path, distribution)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert getattr(tb.capture_provenance(), field) == "0.9.1"


def test_a_package_that_is_not_installed_is_absent() -> None:
    """An interpreter without any installed package has neither the engine nor Julia."""
    program = (
        "import sys\n"
        f"sys.path[:0] = {[str(Path(tb.__file__).parents[2]), str(Path(np.__file__).parents[1])]!r}\n"
        "from oscillatools.accel import tier_benchmark\n"
        "del sys.path[1]\n"
        "provenance = tier_benchmark.capture_provenance()\n"
        "print(provenance.engine, provenance.juliacall)\n"
    )
    done = subprocess.run(
        (sys.executable, "-I", "-S", "-c", program), capture_output=True, check=True, text=True
    )
    assert done.stdout.split() == ["absent", "absent"]


def test_capture_provenance_populates_every_field() -> None:
    """Provenance fills every field."""
    provenance = tb.capture_provenance()
    payload = provenance.to_dict()
    assert set(payload) == {
        "cpu_model",
        "cpu_count",
        "python",
        "numpy",
        "engine",
        "juliacall",
        "rustc",
        "platform",
        "machine",
        "commit",
        "cpu_affinity",
        "loadavg",
    }
    assert payload["python"].count(".") == 2


# ---------------------------------------------------------------------------
# Artefact assembly
# ---------------------------------------------------------------------------


def test_payload_digest_excludes_existing_digest() -> None:
    """The payload digest ignores a stored digest."""
    body = {"a": 1, "b": [2, 3]}
    digest = tb.payload_digest(body)
    stamped = dict(body, payload_sha256=digest)
    assert tb.payload_digest(stamped) == digest


def _example_results() -> list[tb.PrimitiveResult]:
    rows = (
        tb.measured_row("rust", tb.compute_stats([1.0, 1.1])),
        tb.measured_row("python", tb.compute_stats([4.0, 4.2])),
        tb.unavailable_row("julia", "excluded by --tiers"),
    )
    return [
        tb.PrimitiveResult("order_parameter", 8, rows, parity_max_abs_diff=2e-16),
        tb.PrimitiveResult("mean_phase", 8, rows, parity_max_abs_diff=None),
    ]


def test_build_primitive_artifact_has_schema_and_digest() -> None:
    """A primitive artefact carries its schema, environment and digest."""
    provenance = tb.capture_provenance()
    artifact = tb.build_primitive_artifact(
        environment="local",
        generated_utc="2026-06-25T00:00:00Z",
        provenance=provenance,
        parameters={"sizes": [8], "seed": 7},
        results=_example_results(),
    )
    assert artifact["schema_version"] == tb.PRIMITIVE_SCHEMA
    assert artifact["environment"] == "local"
    assert artifact["production_claim_allowed"] is False
    assert len(artifact["results"]) == 2
    assert artifact["payload_sha256"] == tb.payload_digest(artifact)


def test_build_manifest_indexes_primitives() -> None:
    """The manifest indexes every primitive."""
    provenance = tb.capture_provenance()
    manifest = tb.build_manifest(
        generated_utc="2026-06-25T00:00:00Z",
        provenance=provenance,
        parameters={"sizes": [8], "seed": 7},
        results=_example_results(),
        tier_availability={
            "rust": "available",
            "julia": "unavailable: excluded",
            "python": "available",
        },
    )
    assert manifest["schema_version"] == tb.MANIFEST_SCHEMA
    assert manifest["primitive_count"] == 2
    assert manifest["primitives"][0]["operation"] == "order_parameter"
    assert manifest["primitives"][0]["fastest_backend"] == "rust"
    assert manifest["primitives"][0]["backends"] == ["rust", "python", "julia"]
    assert manifest["tier_availability"]["julia"].startswith("unavailable")
    assert manifest["payload_sha256"] == tb.payload_digest(manifest)

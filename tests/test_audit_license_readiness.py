# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for license readiness audit helper
"""Tests for license and commercial-readiness drift gates."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

import pytest
from _script_process import run_script

from tools import audit_license_readiness as _audit_license_readiness

_TOOL = Path("tools/audit_license_readiness.py")


audit_license_readiness = _audit_license_readiness.audit_license_readiness
check_project_metadata = _audit_license_readiness.check_project_metadata
check_required_text = _audit_license_readiness.check_required_text
format_license_readiness = _audit_license_readiness.format_license_readiness
check_spdx_headers = _audit_license_readiness.check_spdx_headers
main = _audit_license_readiness.main


def _canonical_header(prefix: str, description: str) -> list[str]:
    return [
        # REUSE-IgnoreStart
        f"{prefix} SPDX-License-Identifier: AGPL-3.0-or-later",
        # REUSE-IgnoreEnd
        f"{prefix} Commercial license available",
        f"{prefix} © Concepts 1996–2026 Miroslav Šotek. All rights reserved.",
        f"{prefix} © Code 2020–2026 Miroslav Šotek. All rights reserved.",
        f"{prefix} ORCID: 0009-0009-3560-0851",
        f"{prefix} Contact: www.anulum.li | protoscience@anulum.li",
        f"{prefix} SCPN Quantum Control — {description}",
    ]


def _write_ready_project(root: Path) -> None:
    package_root = root / "src" / "scpn_quantum_control"
    docs_root = root / "docs"
    package_root.mkdir(parents=True)
    docs_root.mkdir()
    (root / "pyproject.toml").write_text(
        "\n".join(
            [
                *_canonical_header("#", "Test project configuration"),
                "[project]",
                'license = "AGPL-3.0-or-later"',
                "classifiers = [",
                '    "License :: OSI Approved :: GNU Affero General Public License v3 or later (AGPLv3+)",',
                "]",
            ]
        ),
        encoding="utf-8",
    )
    (root / "LICENSE").write_text(
        "\n".join(
            [
                # REUSE-IgnoreStart
                "SPDX-License-Identifier: AGPL-3.0-or-later",
                # REUSE-IgnoreEnd
                "Commercial license available",
                "This project is dual-licensed:",
                "GNU Affero General Public License v3.0 or later",
                "Commercial license available for proprietary/SaaS use.",
            ]
        ),
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "\n".join(
            [
                "# package",
                "AGPL-3.0-or-later",
                "commercial licence grant",
                "not a separate permissive package today",
                "all in-repository code remains under the AGPL/commercial terms",
            ]
        ),
        encoding="utf-8",
    )
    (docs_root / "core_package_boundary.md").write_text(
        "\n".join(
            [
                "# Core Package Boundary",
                "No file is dual-licensed or permissively relicensed by this document.",
                "not a separate permissive package today",
                "not relicensed",
                "all code currently published in this repository remains under `AGPL-3.0-or-later`",
            ]
        ),
        encoding="utf-8",
    )
    (docs_root / "licensing_faq.md").write_text(
        "\n".join(
            [
                "# Licensing FAQ",
                "AGPL-3.0-or-later",
                "commercial licence",
                "not available as a permissive package today",
            ]
        ),
        encoding="utf-8",
    )
    (package_root / "__init__.py").write_text(
        "\n".join(
            [
                *_canonical_header("#", "Test package"),
                '"""Package."""',
            ]
        ),
        encoding="utf-8",
    )


def test_license_readiness_passes_for_consistent_agpl_commercial_project(tmp_path: Path) -> None:
    """A consistent AGPL-plus-commercial project is ready."""
    _write_ready_project(tmp_path)

    payload = audit_license_readiness(tmp_path)
    summary = format_license_readiness(payload)

    assert payload["ready"] is True
    assert payload["blockers"] == []
    assert "ready: True" in summary


def test_license_readiness_blocks_permissive_metadata_drift(tmp_path: Path) -> None:
    """Permissive licence metadata blocks readiness."""
    _write_ready_project(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        "\n".join(
            [
                "[project]",
                'license = "Apache-2.0"',
                "classifiers = [",
                '    "License :: OSI Approved :: Apache Software License",',
                "]",
            ]
        ),
        encoding="utf-8",
    )

    payload = audit_license_readiness(tmp_path)

    assert payload["ready"] is False
    assert any("pyproject project.license" in blocker for blocker in payload["blockers"])
    assert any("permissive classifier" in blocker for blocker in payload["blockers"])


def test_license_readiness_blocks_missing_boundary_documents(tmp_path: Path) -> None:
    """A missing licensing boundary document blocks readiness."""
    _write_ready_project(tmp_path)
    (tmp_path / "docs" / "licensing_faq.md").unlink()

    payload = audit_license_readiness(tmp_path)

    assert payload["ready"] is False
    assert any("docs/licensing_faq.md" in blocker for blocker in payload["blockers"])


def test_license_readiness_blocks_missing_spdx_header(tmp_path: Path) -> None:
    """A missing SPDX header blocks readiness."""
    _write_ready_project(tmp_path)
    (tmp_path / "src" / "scpn_quantum_control" / "__init__.py").write_text(
        '"""Package without a header."""\n',
        encoding="utf-8",
    )

    payload = audit_license_readiness(tmp_path)

    assert payload["ready"] is False
    assert any("canonical header line 1" in blocker for blocker in payload["blockers"])


def test_license_readiness_blocks_legacy_copyright_spelling(tmp_path: Path) -> None:
    """A legacy copyright spelling blocks readiness."""
    _write_ready_project(tmp_path)
    package = tmp_path / "src" / "scpn_quantum_control" / "__init__.py"
    text = package.read_text(encoding="utf-8").replace(
        "© Concepts 1996–2026 Miroslav Šotek",
        "(c) Concepts 1996-2026 Miroslav Sotek",
    )
    package.write_text(text, encoding="utf-8")

    payload = audit_license_readiness(tmp_path)

    assert payload["ready"] is False
    assert any("non-canonical header line 3" in blocker for blocker in payload["blockers"])


def test_license_readiness_accepts_shebang_and_cross_language_headers(tmp_path: Path) -> None:
    """Shebang lines and other languages' comment headers are accepted."""
    _write_ready_project(tmp_path)
    package = tmp_path / "src" / "scpn_quantum_control" / "__init__.py"
    package.write_text(
        "\n".join(
            [
                "#!/usr/bin/env python3",
                *_canonical_header("#", "Executable test package"),
                '"""Package."""',
            ]
        ),
        encoding="utf-8",
    )
    rust_root = tmp_path / "scpn_quantum_engine" / "src"
    rust_root.mkdir(parents=True)
    (rust_root / "lib.rs").write_text(
        "\n".join([*_canonical_header("//", "Test Rust crate"), "pub fn value() -> u8 { 1 }"]),
        encoding="utf-8",
    )

    payload = audit_license_readiness(tmp_path)

    assert payload["ready"] is True
    header_check = next(
        check for check in payload["checks"] if check["name"] == "source_spdx_headers"
    )
    assert header_check["details"]["scanned_count"] == 3


def test_license_readiness_blocks_missing_header_description(tmp_path: Path) -> None:
    """A malformed description header line blocks readiness."""
    _write_ready_project(tmp_path)
    package = tmp_path / "src" / "scpn_quantum_control" / "__init__.py"
    lines = package.read_text(encoding="utf-8").splitlines()
    lines[6] = "# Test package"
    package.write_text("\n".join(lines), encoding="utf-8")

    payload = audit_license_readiness(tmp_path)

    assert payload["ready"] is False
    assert any("malformed Project — Description" in blocker for blocker in payload["blockers"])


def test_license_readiness_excludes_generated_pnpm_lock(tmp_path: Path) -> None:
    """The generated pnpm lock is not scanned."""
    _write_ready_project(tmp_path)
    studio = tmp_path / "studio-web"
    studio.mkdir()
    (studio / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n", encoding="utf-8")

    payload = audit_license_readiness(tmp_path)

    assert payload["ready"] is True


def test_metadata_and_required_text_report_structural_failures(tmp_path: Path) -> None:
    """Missing or invalid metadata is reported structurally."""
    missing = check_project_metadata(tmp_path)
    assert missing.valid is False
    assert missing.blockers == ("pyproject.toml missing",)

    (tmp_path / "pyproject.toml").write_text('project = "invalid"\n', encoding="utf-8")
    invalid = check_project_metadata(tmp_path)
    assert invalid.valid is False
    assert invalid.blockers == ("pyproject [project] table missing or invalid",)

    _write_ready_project(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text("# Missing licence boundaries\n", encoding="utf-8")
    text_check = check_required_text(tmp_path)
    assert text_check.valid is False
    summary = format_license_readiness(
        {
            "ready": False,
            "project_root": tmp_path.as_posix(),
            "checks": [text_check.to_dict()],
        }
    )
    assert "missing required wording" in summary


def _track(root: Path, *names: str) -> None:
    """Make ``root`` a repository that tracks ``names``."""
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-f", "--", *names], check=True)


def test_the_scan_reads_the_tracked_files_of_a_repository(tmp_path: Path) -> None:
    """Tracked files are scanned in order under their exact names; a plain folder is read whole."""
    for name in ("z.py", "a.rs", "ž.py", "untracked.py"):
        (tmp_path / name).write_text("", encoding="utf-8")
    plain = check_spdx_headers(tmp_path)
    assert plain.details["scanned"] == ["a.rs", "untracked.py", "z.py", "ž.py"]

    _track(tmp_path, "z.py", "a.rs", "ž.py")

    tracked = check_spdx_headers(tmp_path)
    assert tracked.details == {"scanned_count": 3, "scanned": ["a.rs", "z.py", "ž.py"]}


def test_a_machine_without_git_scans_the_files_of_the_folder(tmp_path: Path) -> None:
    """The audit without Git still finds an untracked source without its licence header."""
    _write_ready_project(tmp_path)
    (tmp_path / "src" / "bare.py").write_text("VALUE = 1\n", encoding="utf-8")
    _track(tmp_path, "pyproject.toml")
    empty = tmp_path / "no-tools"
    empty.mkdir()

    result = run_script(_TOOL, "--root", tmp_path, env={**os.environ, "PATH": str(empty)})

    assert result.returncode == 1, result.stderr
    assert "src/bare.py" in result.stdout


def test_header_scan_filters_missing_unsupported_and_ignored_tracked_paths(
    tmp_path: Path,
) -> None:
    """Tracked files that are gone, generated, excluded or of another kind are not scanned."""
    names = ("studio-web/pnpm-lock.yaml", "target/ignored.py", "notes.txt", "missing.py", "a.py")
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("x\n", encoding="utf-8")
    _track(tmp_path, *names)
    (tmp_path / "missing.py").unlink()

    assert check_spdx_headers(tmp_path).details == {"scanned_count": 1, "scanned": ["a.py"]}


@pytest.mark.parametrize(
    "description_line",
    [
        "SCPN Quantum Control — missing comment prefix",
        "# — missing project",
        "# SCPN Quantum Control — ",
    ],
)
def test_header_parser_rejects_malformed_descriptions(
    tmp_path: Path, description_line: str
) -> None:
    """A malformed description header is named."""
    lines = _canonical_header("#", "Test module")
    lines[6] = description_line

    (tmp_path / "module.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    check = check_spdx_headers(tmp_path)

    assert not check.valid
    assert check.blockers == ("module.py: malformed Project — Description header line",)


def test_license_readiness_cli_supports_json_and_failure_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command reports in JSON or text and fails when not ready."""
    _write_ready_project(tmp_path)

    assert main(["--root", str(tmp_path), "--json"]) == 0
    assert '"ready": true' in capsys.readouterr().out

    (tmp_path / "README.md").unlink()
    assert main(["--root", str(tmp_path)]) == 1
    assert "ready: False" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("instant", "concepts", "code", "accepted"),
    [
        ("2026-12-31T23:59:59Z", "2026", "2026", True),
        ("2026-12-31T23:59:59Z", "2027", "2027", False),
        ("2027-01-01T00:00:00Z", "2026", "2026", True),
        ("2027-01-01T00:00:00Z", "2027", "2027", True),
        ("2027-01-01T00:00:00Z", "2026", "2027", False),
        ("2027-01-01T00:00:00Z", "2027", "2026", False),
        ("2027-01-01T00:00:00Z", "2028", "2028", False),
        ("2027-01-01T00:00:00Z", "2025", "2025", False),
        ("2027-01-01T00:00:00Z", "２０２７", "２０２７", False),
        ("2027-01-01T00:59:59+01:00", "2027", "2027", False),
        ("2026-12-31T19:00:00-05:00", "2027", "2027", True),
        ("2029-01-01T00:00:00Z", "2027", "2027", True),
    ],
)
def test_utc_header_years(
    tmp_path: Path, instant: str, concepts: str, code: str, accepted: bool
) -> None:
    """The same pair must be valid at the captured UTC instant."""
    lines = _canonical_header("#", "Year boundary")
    lines[2] = lines[2].replace("2026", concepts)
    lines[3] = lines[3].replace("2026", code)
    (tmp_path / "sample.py").write_text(
        "#!/usr/bin/env python3\n" + "\n".join(lines), encoding="utf-8"
    )
    result = check_spdx_headers(tmp_path, now=datetime.fromisoformat(instant))
    assert result.details["scanned_count"] == 1
    assert result.valid is accepted


def test_reject_naive_header_clock(tmp_path: Path) -> None:
    """Local machine timezone must not determine the accepted year."""
    with pytest.raises(ValueError, match="aware"):
        check_spdx_headers(tmp_path, now=datetime.fromisoformat("2027-01-01T00:00:00"))

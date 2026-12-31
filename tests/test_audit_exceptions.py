# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests of the advisories that the dependency audits accept
"""Ask for the exceptions of the committed locks and run the audit steps that use them."""

from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml
from _script_process import REPOSITORY, run_script

from tools.audit_exceptions import (
    EXCEPTIONS,
    ExpiredExceptionError,
    accepted_advisories,
    main,
)

TOOL = REPOSITORY / "tools" / "audit_exceptions.py"
PILLOW = "CVE-2026-137940"
METEORJSON = ["GHSA-qqhf-38q8-r27p", "GHSA-qrww-563p-hxwh", "GHSA-42ff-wvjr-wm4m"]
PYDANTIC = ["GHSA-955g-x97g-8mcp", "GHSA-gj4f-r7mf-jjxh", "GHSA-3r8g-cqwr-jr29"]
LAST_DAY = date(2027, 1, 21)
PILLOW_LAST_DAY = date(2027, 2, 5)


def test_only_the_named_locks_need_an_exception() -> None:
    """Every exception is in use, and no other committed lock pins an excepted release."""
    needed = {}
    for path in sorted(REPOSITORY.glob("requirements-ci-*.txt")):
        text = re.sub(r"(?m)^-r .*$", "", path.read_text(encoding="utf-8"))
        if accepted := accepted_advisories(text, LAST_DAY):
            needed[path.name.removeprefix("requirements-ci-").removesuffix("-linux.txt")] = (
                accepted
            )
    assert needed == {
        "py312": [PILLOW, *METEORJSON],
        "py313": [PILLOW, *METEORJSON],
        "py315": [PILLOW, *METEORJSON],
        "sdk-cirq-py315": [PILLOW],
        "sdk-dwave-py315": METEORJSON,
        "sdk-ibm-py315": METEORJSON,
        "sdk-iqm-py313": PYDANTIC,
        "sdk-pasqal-py315": [PILLOW],
        "sdk-quandela-py313": [PILLOW],
        "sdk-quera-py313": [PILLOW],
        "sdk-strangeworks-py315": ["CVE-2026-85394", "CVE-2024-23342"],
        "topology-py313": [PILLOW],
        "xvalidate-py312": [PILLOW],
    }


def test_each_exception_names_one_release_a_reason_and_a_day() -> None:
    """No exception is open-ended, unexplained or valid for more than one release."""
    assert len({item.advisory for item in EXCEPTIONS}) == len(EXCEPTIONS) == 9
    for item in EXCEPTIONS:
        assert re.fullmatch(r"CVE-\d{4}-\d{4,}|GHSA(-[2-9cfghjmpqrvwx]{4}){3}", item.advisory)
        assert re.fullmatch(r"[a-z0-9-]+==\d+(\.\d+)+", item.pin)
        assert re.match(
            r"No fixed release\. |Fixed in [\d.]+, but iqm-client up to [\d.]+ needs ", item.reason
        )
        assert item.review_by == (PILLOW_LAST_DAY if item.advisory == PILLOW else LAST_DAY)


def test_an_exception_ends_after_its_last_day_and_with_the_release() -> None:
    """The day after fails, and another version of the package has no exception."""
    after = PILLOW_LAST_DAY + timedelta(days=1)
    assert accepted_advisories("pillow==13.0.0\n", PILLOW_LAST_DAY) == [PILLOW]
    with pytest.raises(ExpiredExceptionError, match=rf"{PILLOW} \(pillow==13\.0\.0\)"):
        accepted_advisories("pillow==13.0.0\n", after)
    assert accepted_advisories("pillow==13.0.1\nnumpy==2.5.5\n", after) == []


def test_the_command_prints_options_or_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One line for the shell, an empty one without exceptions, and status 2 otherwise."""
    lock = tmp_path / "requirements.txt"
    lock.write_text("ecdsa==0.19.2\npython-jose[cryptography]==3.5.0\n", encoding="utf-8")
    assert main([str(lock), "--today", "2027-01-21"]) == 0
    assert capsys.readouterr().out == "--ignore-vuln CVE-2026-85394 --ignore-vuln CVE-2024-23342\n"
    assert main([str(lock), "--today", "2027-01-22"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "review these exceptions: CVE-2026-85394 (python-jose==3.5.0), CVE-2024-23342" in (
        captured.err
    )
    assert main([str(tmp_path / "absent.txt")]) == 2
    assert "absent.txt" in capsys.readouterr().err
    lock.write_text("numpy>=2\n", encoding="utf-8")
    assert main([str(lock)]) == 2
    assert "cannot audit 'numpy>=2'" in capsys.readouterr().err

    lock.write_text("numpy==2.5.5\n", encoding="utf-8")
    done = run_script(TOOL, lock)
    assert (done.returncode, done.stdout, done.stderr) == (0, "\n", "")


def test_every_audit_step_asks_the_command_and_names_no_advisory() -> None:
    """A step that calls the audit gets its exceptions here, before the audit starts."""
    steps = {}
    for path in sorted((REPOSITORY / ".github" / "workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        assert "--ignore-vuln" not in text, path.name
        for job in yaml.safe_load(text)["jobs"].values():
            for step in job.get("steps", []):
                if re.search(r"pip[-_]audit .*(?:--strict|-r )", step.get("run", "")):
                    steps[step["name"]] = step["run"]
    assert set(steps) == {
        "Audit every tracked Python dependency lock",
        "Audit the committed cross-validation extra lock",
        "Audit the committed native CPU dependency additions",
        "Audit the committed topology extra lock",
        "Audit the complete provider SDK lock",
    }
    asks = 'exceptions=$(python tools/audit_exceptions.py "$lock")\n'
    for name, run in steps.items():
        if name == "Audit the committed native CPU dependency additions":
            continue  # this lock needs none
        assert run.index(asks) < run.index('read -r -a accepted <<< "$exceptions"\n'), name
        assert '"${accepted[@]}"' in run[run.index(asks) :], name

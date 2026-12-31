# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — supply-chain workflow contracts
"""Pin CI dependency acquisition to immutable, hash-verified inputs."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml
from packaging.specifiers import SpecifierSet


def _workflow(path: str) -> str:
    """Return one tracked workflow as UTF-8 text."""
    return Path(path).read_text(encoding="utf-8")


def test_minimal_install_uses_locked_dependencies_and_hashed_local_wheels() -> None:
    """Keep the no-extra install real without unverified package acquisition."""
    workflow = _workflow(".github/workflows/ci-runtime-package.yml")
    start = workflow.index("  minimal-install:")
    block = workflow[start:]

    assert "requirements-ci-minimal-install-py312-linux.txt" in block
    assert block.count("python -m build --wheel --no-isolation") == 2
    assert "sha256(wheel.read_bytes()).hexdigest()" in block
    assert "python -m pip install --no-deps --require-hashes" in block
    assert "pip install ./oscillatools" not in block
    assert "pip install pytest hypothesis" not in block


def test_every_action_is_pinned_to_one_commit_with_its_release_named() -> None:
    """Keep each action at one exact commit in all workflows, beside the release it belongs to.

    The commit itself is not repeated here: a second copy of the pin would refuse every update
    and prove nothing about the first.
    """
    used = re.compile(r"^\s*(?:- )?uses:\s*(?P<action>[^\s@]+)(?:@(?P<pin>.*))?$")
    pinned = re.compile(r"(?P<commit>[0-9a-f]{40}) +# v\d+(?:\.\d+)+")
    commits: dict[str, set[str]] = {}
    for path in sorted(Path(".github").rglob("*.yml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            found = used.match(line)
            if found is None or found["action"].startswith("./"):
                continue
            pin = pinned.fullmatch(found["pin"] or "")
            assert pin is not None, f"{path}:{number}: {line.strip()}"
            family = "/".join(found["action"].split("/")[:2])
            commits.setdefault(family, set()).add(pin["commit"])

    assert {"actions/checkout", "github/codeql-action", "pnpm/action-setup"} <= commits.keys()
    assert {family: pins for family, pins in commits.items() if len(pins) > 1} == {}


def test_no_job_repeats_the_version_of_a_locked_package() -> None:
    """A job compares an installed release with its lock, which is the only place of the version."""
    workflows = sorted(Path(".github/workflows").glob("*.yml"))
    compared = []
    for workflow in workflows:
        text = workflow.read_text(encoding="utf-8")
        assert not re.search(r"__version__ == ['\"]", text), workflow
        for name, lock in re.findall(
            r"assert f'\\n([\w-]+)==.* in pathlib\.Path\('([^']+)'\)", text
        ):
            assert f"\n{name}==" in Path(lock).read_text(encoding="utf-8"), workflow
            compared.append(name)
    assert compared


def test_each_directory_gets_one_update_proposal_at_a_time() -> None:
    """Updates of one directory arrive together, so one branch and one CI run decide them."""
    updates = yaml.safe_load(_workflow(".github/dependabot.yml"))["updates"]
    proposing = [entry for entry in updates if entry.get("open-pull-requests-limit") != 0]

    assert proposing
    for entry in proposing:
        groups = entry["groups"]
        assert [group["patterns"] for group in groups.values()] == [["*"]], entry["directory"]


def test_ci_lock_inputs_cover_the_new_security_and_typing_surfaces() -> None:
    """Bind optional runtimes and YAML typing to generated hash closures."""
    for stem, name in (
        ("requirements-ci-minimal-install-py312-linux", "pytest"),
        ("requirements-ci-minimal-install-py312-linux", "hypothesis"),
        ("requirements-ci-quimb-py315-linux", "quimb"),
        ("requirements-ci-topology-py313-linux", "ripser"),
    ):
        pins = re.findall(rf"(?m)^{name}==(\S+)$", Path(f"{stem}.in").read_text(encoding="utf-8"))
        assert len(pins) == 1, f"{stem}.in must pin {name} exactly once"
        lock = Path(f"{stem}.txt").read_text(encoding="utf-8")
        assert f"\n{name}=={pins[0]} \\\n    --hash=sha256:" in lock
    topology_lock = Path("requirements-ci-topology-py313-linux.txt").read_text(encoding="utf-8")
    assert "--constraint requirements-ci-py313-linux.txt" in topology_lock

    for path in (
        "requirements-ci-minimal-install-py312-linux.txt",
        "requirements-ci-quimb-py315-linux.txt",
        "requirements-ci-topology-py313-linux.txt",
    ):
        lock = Path(path).read_text(encoding="utf-8")
        assert "--hash=sha256:" in lock

    (typing_pin,) = re.findall(
        r"(?m)^types-PyYAML==(\S+)$", Path("requirements-dev.txt").read_text(encoding="utf-8")
    )
    for path in (
        "requirements-ci-py312-linux.txt",
        "requirements-ci-py313-linux.txt",
        "requirements-ci-py315-linux.txt",
    ):
        lock = Path(path).read_text(encoding="utf-8")
        assert f"\ntypes-pyyaml=={typing_pin} \\\n" in lock


def test_cross_validation_extra_is_locked_and_run_without_skips() -> None:
    """Pin dynamiqs in a hash closure on the 3.12 base and fail the CI run on any skip."""
    xvalidate_input = Path("requirements-ci-xvalidate-py312-linux.in").read_text(encoding="utf-8")
    xvalidate_lock = Path("requirements-ci-xvalidate-py312-linux.txt").read_text(encoding="utf-8")
    workflow = Path(".github/workflows/ci-python-tests.yml").read_text(encoding="utf-8")
    assert "dynamiqs==0.3.7" in xvalidate_input
    assert "--constraint requirements-ci-py312-linux.txt" in xvalidate_lock
    assert "dynamiqs==0.3.7 \\" in xvalidate_lock
    assert "--hash=sha256:" in xvalidate_lock
    assert "-r requirements-ci-xvalidate-py312-linux.txt" in workflow
    assert "tests/test_cross_validation_qutip_dynamiqs.py" in workflow
    assert 'grep -q "^SKIPPED"' in workflow


def test_oscillatools_framework_tier_lane_runs_every_framework_test() -> None:
    """Run every oscillatools test that skips without JAX or torch in the lane that installs both."""
    workflow = yaml.safe_load(
        Path(".github/workflows/ci-python-tests.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["oscillatools-jax-torch-tiers"]["steps"]
    commands = "\n".join(str(step.get("run", "")) for step in steps)
    framework_skip = re.compile(r"importorskip\(\s*[\"'](?:jax|torch)")
    tier_tests = sorted(
        path.name
        for path in Path("oscillatools/tests").glob("test_*.py")
        if framework_skip.search(path.read_text(encoding="utf-8"))
    )
    assert tier_tests
    assert [name for name in tier_tests if f"tests/{name}" not in commands] == []
    assert "-r requirements-ci-jax-py315-linux.txt" in commands
    assert "-r requirements-ci-torch-cpu-py315-linux.txt" in commands
    assert "could not import '(jax|torch)" in commands


def test_dependency_audit_blocks_without_an_answer(tmp_path: Path) -> None:
    """The step names no advisory itself, and it fails when the database cannot be reached."""
    job = yaml.safe_load(_workflow(".github/workflows/ci-security.yml"))["jobs"]["security"]
    assert not job.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in job["steps"])
    steps = {step.get("name"): step for step in job["steps"]}
    audit = steps["Audit every tracked Python dependency lock"]
    assert audit["shell"] == "bash"
    assert "--ignore-vuln" not in audit["run"]
    assert "pip-audit --strict --no-deps --disable-pip " in audit["run"]

    checkout = tmp_path / "checkout"
    (checkout / "tools").mkdir(parents=True)
    for name in ("write_lock_audit_inputs.py", "audit_exceptions.py"):
        (checkout / "tools" / name).write_bytes(Path("tools", name).read_bytes())
    (checkout / "requirements.txt").write_text("packaging==26.0\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=checkout, check=True)
    subprocess.run(["git", "add", "requirements.txt"], cwd=checkout, check=True)
    programs = os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])
    closed = {name: "http://127.0.0.1:9" for name in ("HTTPS_PROXY", "https_proxy")}
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", audit["run"]],
        cwd=checkout,
        env=os.environ | closed | {"PATH": programs, "RUNNER_TEMP": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert (done.returncode, done.stdout) == (1, "requirements.txt\n")
    assert "proxy" in done.stderr.lower()


def test_every_web_lock_is_audited_whole_and_blocks() -> None:
    """The required security workflow audits the one web lock, with nothing left out or ignored."""
    tracked = subprocess.run(
        ["git", "ls-files", "*pnpm-lock.yaml", "*package-lock.json", "*yarn.lock"],
        capture_output=True,
        check=True,
        text=True,
    )
    assert tracked.stdout.split() == ["studio-web/pnpm-lock.yaml"]
    job = yaml.safe_load(_workflow(".github/workflows/ci-security.yml"))["jobs"]["web-audit"]
    assert job["defaults"]["run"]["working-directory"] == "studio-web"
    assert [step["run"] for step in job["steps"] if "run" in step] == ["pnpm audit"]
    assert not any("continue-on-error" in part or "if" in part for part in (job, *job["steps"]))
    assert "auditConfig" not in Path("studio-web/pnpm-workspace.yaml").read_text(encoding="utf-8")


def test_the_web_lock_holds_no_release_that_an_override_replaces() -> None:
    """Each override names a package of the lock, and no locked release lies in its range."""
    workspace = yaml.safe_load(Path("studio-web/pnpm-workspace.yaml").read_text(encoding="utf-8"))
    lock = yaml.safe_load(Path("studio-web/pnpm-lock.yaml").read_text(encoding="utf-8"))
    assert lock["overrides"] == workspace["overrides"]
    locked = [entry.rpartition("@") for entry in lock["packages"]]
    for selector in workspace["overrides"]:
        name, _, replaced = selector.rpartition("@")
        releases = [release for package, _, release in locked if package == name]
        assert releases, name
        affected = SpecifierSet(replaced.replace(" ", ","))
        assert not [release for release in releases if release in affected], name


def test_the_typedoc_patch_goes_with_the_minimatch_override() -> None:
    """The patch applies to the locked TypeDoc release only while the override needs it."""
    workspace = yaml.safe_load(Path("studio-web/pnpm-workspace.yaml").read_text(encoding="utf-8"))
    package = json.loads(Path("studio-web/package.json").read_text(encoding="utf-8"))
    release = f"typedoc@{package['devDependencies']['typedoc']}"
    [selector] = [key for key in workspace["overrides"] if key.startswith("minimatch@")]
    replacement = workspace["overrides"][selector]
    assert replacement.startswith("^11.")
    assert selector == f"minimatch@<{replacement.removeprefix('^')}"
    assert workspace["patchedDependencies"] == {release: f"patches/{release}.patch"}
    patches = Path("studio-web/patches")
    assert [path.name for path in patches.iterdir()] == [f"{release}.patch"]
    changed = (patches / f"{release}.patch").read_text(encoding="utf-8")
    assert [line for line in changed.splitlines() if "matchOne" in line] == [
        "-      return mini.set.some((row) => mini.matchOne("
    ]


def test_security_scan_covers_production_and_tooling_code() -> None:
    """Bandit at medium severity scans src, scripts and tools, leaving out only test code."""
    workflow = yaml.safe_load(_workflow(".github/workflows/ci-security.yml"))
    runs = [step.get("run", "") for step in workflow["jobs"]["security"]["steps"]]
    bandit = [run for run in runs if run.startswith("bandit")]
    assert bandit == ["bandit -r src/ scripts/ tools/ -x tools/tests -ll -q"]
    tool_sources = Path("tools").glob("*.py")
    assert not [path for path in tool_sources if "nosec B108" in path.read_text(encoding="utf-8")]


def test_only_a_job_that_publishes_or_signs_can_mint_an_identity_token() -> None:
    """Keep the token of trusted publishing away from the jobs that build and test."""
    exchanges = (
        "pypa/gh-action-pypi-publish",
        "ossf/scorecard-action",
        "actions/deploy-pages",
        "actions/attest",
        "sigstore/",
        "docker/",
    )
    holders = []
    for path in sorted(Path(".github/workflows").glob("*.yml")):
        workflow = yaml.safe_load(_workflow(str(path)))
        shared = workflow.get("permissions") or {}
        assert not isinstance(shared, dict) or shared.get("id-token") != "write", path.name
        for name, job in workflow["jobs"].items():
            granted = job.get("permissions") or {}
            if isinstance(granted, dict) and granted.get("id-token") == "write":
                used = [step.get("uses", "") for step in job.get("steps", [])]
                assert any(use.startswith(exchanges) for use in used), f"{path.name}: {name}"
                holders.append((path.name, name))
    assert ("rust-wheels.yml", "publish") in holders

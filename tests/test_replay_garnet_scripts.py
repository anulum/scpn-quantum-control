# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Garnet replay script tests
"""Run the two Garnet replay scripts against stand-in component repositories.

The stand-ins are real modules in a temporary repositories tree. Each replay launches them as separate
interpreters exactly as it launches the sibling repositories, so the tests exercise the real orchestration:
which component runs, with which arguments, in which isolated environment, and how a failure is reported.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PARITY = REPO_ROOT / "scripts" / "replay_garnet_parity_forecasts.py"
LAG = REPO_ROOT / "scripts" / "replay_garnet_lag.py"

# Each stand-in reports its own module name, arguments and isolation facts as JSON on stdout.
_REPORT = (
    "import json, os, sys\n"
    "args = sys.argv[1:]\n"
    "facts = {'module': __spec__.name, 'args': args, 'no_site': sys.flags.no_site,\n"
    "         'safe_path': sys.flags.safe_path, 'env': sorted(os.environ)}\n"
)
_COMPONENTS = {
    "SCPN-QC-ANALYSIS/src/scpn_qc_analysis/garnet_parity.py": _REPORT
    + "if os.path.exists(os.path.join(args[0], 'fail')) and args[1] == '3':\n"
    "    sys.stderr.write('stand-in refused epoch 3'); sys.exit(1)\n"
    "facts['target'] = {'calibration': 'cal-' + args[1]}\n"
    "print(json.dumps(facts))\n",
    "SCPN-QC-ANALYSIS/src/scpn_qc_analysis/garnet_lag.py": _REPORT + "print(json.dumps(facts))\n",
    "SCPN-QC-LEARN/src/scpn_qc_learn/garnet_forecast.py": _REPORT + "print(json.dumps(facts))\n",
    "SCPN-QC-LEARN/src/scpn_qc_learn/garnet_mixed.py": _REPORT + "print(json.dumps(facts))\n",
    "SCPN-QC-LEARN/src/scpn_qc_learn/garnet_lag.py": _REPORT
    + "facts.update(policy_sha256='p', cutoff_sha256='c', feature_sha256='f')\n"
    "print(json.dumps(facts))\n",
    "SCPN-QC-LEARN/src/scpn_qc_learn/_forecast_wire.py": "",
    "SCPN-QC-BENCH/src/scpn_qc_bench/garnet_score.py": "import json, os, sys\n"
    "print(json.dumps(sorted(os.listdir(sys.argv[1]))))\n",
    "SCPN-QC-BENCH/src/scpn_qc_bench/garnet_mixed_score.py": "import json, os, sys\n"
    "print(json.dumps({'files': sorted(os.listdir(sys.argv[1])),\n"
    "                  'receipts': json.load(open(sys.argv[2], encoding='utf-8'))}))\n",
    "SCPN-QC-BENCH/src/scpn_qc_bench/garnet_lag_score.py": "import json, os, sys\n"
    "print(json.dumps(sorted(os.listdir(sys.argv[1]))))\n",
}


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def repositories(tmp_path: Path) -> Path:
    """Supply the stand-in component repositories, one package per component."""
    root = tmp_path / "repositories"
    for relative, source in _COMPONENTS.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        (path.parent / "__init__.py").write_text("", encoding="utf-8")
        path.write_text(source, encoding="utf-8")
    (root / "SCPN-QC-HAL/src").mkdir(parents=True)
    return root


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """Supply an archive directory; the stand-ins only read its path."""
    path = tmp_path / "archive"
    path.mkdir()
    return path


def test_parity_replay_runs_every_epoch_in_isolated_components(
    repositories: Path, archive: Path
) -> None:
    """Folds, both baselines and labels are written per epoch and scored once, by isolated interpreters."""
    module = _load(PARITY, "replay_garnet_parity_forecasts")
    files = json.loads(module.replay(archive, repositories))
    epochs = [f"epoch-{e:02d}" for e in range(1, 13)]
    assert files == sorted(
        [f"{s}.label.json" for s in epochs]
        + [
            f"{s}.{kind}.json"
            for s in epochs[1:]
            for kind in ("fold", "last_epoch", "pooled_past")
        ]
    )


def test_parity_mixed_replay_registers_each_bundle_before_scoring(
    repositories: Path, archive: Path
) -> None:
    """The mixed candidate is registered by its digest per target calibration before the score runs."""
    module = _load(PARITY, "replay_garnet_parity_forecasts")
    report = json.loads(module.replay(archive, repositories, mixed=True))
    assert "registered-mixed.json" in report["files"]
    assert sorted(report["receipts"]) == [f"cal-{e}" for e in sorted(str(e) for e in range(2, 13))]
    assert all(len(digest) == 64 for digest in report["receipts"].values())


def test_parity_component_failure_names_the_component(repositories: Path, archive: Path) -> None:
    """A failing component stops the replay with its own message."""
    module = _load(PARITY, "replay_garnet_parity_forecasts")
    (archive / "fail").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="ANALYSIS failed: stand-in refused epoch 3"):
        module.replay(archive, repositories)


def test_parity_cli_reports_and_refuses(repositories: Path, archive: Path) -> None:
    """The real CLI prints the score and exits 2 with the reason when a component fails."""
    argv = [
        sys.executable,
        str(PARITY),
        "--archive",
        str(archive),
        "--repositories",
        str(repositories),
    ]
    passed = subprocess.run(argv, capture_output=True, text=True, timeout=300, check=False)
    assert passed.returncode == 0, passed.stderr
    assert "epoch-12.label.json" in json.loads(passed.stdout)
    (archive / "fail").write_text("", encoding="utf-8")
    refused = subprocess.run(argv, capture_output=True, text=True, timeout=300, check=False)
    assert refused.returncode == 2 and "ANALYSIS failed" in refused.stderr


def test_lag_namespace_isolates_the_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bubblewrap command clears the environment and binds only the three modules and the fold data."""
    module = _load(LAG, "replay_garnet_lag")
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/bwrap")
    learn, fold, features = tmp_path / "learn", tmp_path / "fold.json", tmp_path / "features.json"
    command = module._namespace(learn, fold, features)
    assert command[0] == "/usr/bin/bwrap" and command[-2:] == ["-S", "-P"]
    assert {"--unshare-all", "--clearenv", "--die-with-parent"} <= set(command)
    binds = [command[i + 1 : i + 3] for i, arg in enumerate(command) if arg == "--ro-bind"]
    assert all(
        [str(learn / name), "/app/scpn_qc_learn/" + name] in binds for name in module.MODULES
    )
    assert [str(fold), "/input/fold.json"] in binds and [
        str(features),
        "/input/features.json",
    ] in binds
    assert "/input/features.json" not in module._namespace(learn, fold, None)


def test_lag_namespace_requires_bubblewrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without bubblewrap the replay refuses instead of predicting outside the namespace."""
    module = _load(LAG, "replay_garnet_lag")
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="requires Linux with bubblewrap"):
        module._namespace(tmp_path, tmp_path / "fold.json", None)


def test_lag_replay_registers_before_labels(
    repositories: Path, archive: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each epoch's prediction is registered with its digests before its label is written."""
    module = _load(LAG, "replay_garnet_lag")
    learn_root = repositories / "SCPN-QC-LEARN/src"
    monkeypatch.setattr(
        module,
        "_namespace",
        lambda learn, fold, features: [
            "/usr/bin/env",
            f"PYTHONPATH={learn_root}",
            sys.executable,
            "-S",
            "-P",
        ],
    )
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    files = json.loads(module.replay(archive, repositories, campaign))
    assert "epoch-02.registration.json" in files and "epoch-12.lag.json" in files
    receipt = json.loads((campaign / "epoch-05.registration.json").read_text(encoding="utf-8"))
    assert (
        receipt["target_epoch"] == 5
        and receipt["policy_sha256"] == "p"
        and len(receipt["forecast_sha256"]) == 64
    )
    features = json.loads((campaign / "epoch-04.features.json").read_text(encoding="utf-8"))
    assert features["profile"] == "garnet-lag-prefix.v1" and len(features["rows"]) == 3
    with pytest.raises(ValueError, match="expected an empty campaign directory"):
        module.replay(archive, repositories, campaign)


def test_lag_cli_refuses_without_bubblewrap(
    repositories: Path, archive: Path, tmp_path: Path
) -> None:
    """With no bubblewrap on the search path the real CLI exits 2 and names the requirement."""
    empty = tmp_path / "no-tools"
    empty.mkdir()
    env = {**os.environ, "PATH": str(empty)}
    result = subprocess.run(
        [sys.executable, str(LAG), "--archive", str(archive), "--repositories", str(repositories)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert result.returncode == 2 and "bubblewrap" in result.stderr

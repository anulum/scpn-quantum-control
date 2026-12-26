# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Studio executive replay handler tests
"""Tests for the hardware-result-pack re-verification ``replay`` handler."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from scpn_quantum_control.differentiable_claim_ledger import REPO_ROOT
    from scpn_quantum_control.hardware_result_packs import (
        MANIFEST_RELATIVE_PATH,
        load_manifest,
    )
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_replay import (
        REPLAY_VERB,
        ReplayActionHandler,
    )
else:
    pytest.importorskip("scpn_studio_platform", reason="studio extra not installed")
    from scpn_quantum_control.differentiable_claim_ledger import REPO_ROOT
    from scpn_quantum_control.hardware_result_packs import (
        MANIFEST_RELATIVE_PATH,
        load_manifest,
    )
    from scpn_quantum_control.studio.executive import (
        ActionRegistry,
        ExecutiveRequest,
        preview_action,
        resolve_verb_contract,
        run_action,
    )
    from scpn_quantum_control.studio.executive_replay import (
        REPLAY_VERB,
        ReplayActionHandler,
    )

_COMMITTED_PACK_IDS = [
    str(pack["id"]) for pack in load_manifest(REPO_ROOT / MANIFEST_RELATIVE_PATH)["packs"]
]


def _registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(ReplayActionHandler())
    return registry


def _request(*, backend: str | None = None, **parameters: Any) -> ExecutiveRequest:
    return ExecutiveRequest(
        verb=REPLAY_VERB, action_id="replay-packs", parameters=parameters, backend=backend
    )


# --------------------------------------------------------------------------- #
# end-to-end
# --------------------------------------------------------------------------- #
def test_replay_reverifies_every_committed_pack() -> None:
    """Re-verify every committed pack through the public replay action."""
    record = run_action(_request(), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    outputs = record.result.outputs
    assert outputs["replay_schema"] == "studio.evidence-replay.v1"
    assert outputs["replay_passed"] is True
    assert outputs["manifest"] == "data/hardware_result_packs/manifest.json"
    assert outputs["manifest_schema_version"] == 1
    assert outputs["pack_count"] == len(_COMMITTED_PACK_IDS)
    assert outputs["artifact_count"] >= outputs["pack_count"]
    assert [pack["id"] for pack in outputs["packs"]] == _COMMITTED_PACK_IDS
    assert all(pack["artifact_count"] >= 1 for pack in outputs["packs"])
    assert record.script is not None


def test_replay_selected_pack_only() -> None:
    """Restrict replay to one selected committed result pack."""
    record = run_action(_request(pack_ids=[_COMMITTED_PACK_IDS[0]]), registry=_registry())
    assert record.result.status == "succeeded", record.result.error
    outputs = record.result.outputs
    assert outputs["pack_count"] == 1
    assert outputs["packs"][0]["id"] == _COMMITTED_PACK_IDS[0]


def test_replay_fails_closed_on_unknown_pack_id() -> None:
    """Seal a failed result when the requested pack does not exist."""
    record = run_action(_request(pack_ids=["nonexistent-pack"]), registry=_registry())
    assert record.result.status == "failed"
    assert record.result.error is not None
    assert "unknown hardware result-pack IDs" in record.result.error
    assert record.script is None


def test_replay_fails_closed_on_artifact_drift(tmp_path: Path) -> None:
    """Reject a copied result pack after its raw artefact bytes drift."""
    import json
    import shutil

    from scpn_quantum_control.hardware_result_packs import verify_manifest

    manifest_path = REPO_ROOT / MANIFEST_RELATIVE_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pack = manifest["packs"][0]
    artifact = pack["artifacts"][0]
    source = REPO_ROOT / artifact["path"]
    target = tmp_path / artifact["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, target)
    target.write_bytes(target.read_bytes() + b"\n")
    drifted_manifest = tmp_path / "manifest.json"
    drifted_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="size mismatch"):
        verify_manifest(drifted_manifest, repo_root=tmp_path, pack_ids={str(pack["id"])})


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #
def test_replay_plan_defaults_python_backend_all_packs() -> None:
    """Expose the read-only all-pack plan with its Python backend."""
    plan = preview_action(_request(), registry=_registry())
    assert plan.backend == "python"
    assert plan.requires_approval is False
    assert len(plan.steps) == 5
    assert "all committed packs" in plan.steps[1]
    assert plan.parameters["pack_ids"] is None


def test_replay_plan_names_the_selection() -> None:
    """Describe a bounded selected-pack plan explicitly."""
    plan = preview_action(_request(pack_ids=list(_COMMITTED_PACK_IDS[:2])), registry=_registry())
    assert "2 selected pack(s)" in plan.steps[1]
    assert plan.parameters["pack_ids"] == sorted(_COMMITTED_PACK_IDS[:2])


def test_replay_rejects_undeclared_backend() -> None:
    """Reject a backend absent from the public replay contract."""
    handler = ReplayActionHandler()
    contract = resolve_verb_contract(REPLAY_VERB)
    with pytest.raises(ValueError, match="is not declared for the replay verb"):
        handler.plan(_request(backend="abacus"), contract)


# --------------------------------------------------------------------------- #
# generated script
# --------------------------------------------------------------------------- #
def test_generated_replay_script_embeds_summary_and_compiles() -> None:
    """Generate valid source carrying the sealed replay summary."""
    record = run_action(_request(), registry=_registry())
    assert record.script is not None
    source = record.script.source
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    compile(source, record.script.filename, "exec")
    assert record.script.filename == "replay_replay_packs.py"
    assert "verify_manifest" in source
    assert f"EXPECTED_PACK_COUNT = {record.result.outputs['pack_count']!r}" in source
    assert f"EXPECTED_ARTIFACT_COUNT = {record.result.outputs['artifact_count']!r}" in source
    assert "PACK_IDS = None" in source
    assert record.script.digest.startswith("sha256:")


def test_generated_selected_replay_script_embeds_pack_ids() -> None:
    """Embed the explicit selected-pack set in the reproduction script."""
    record = run_action(_request(pack_ids=[_COMMITTED_PACK_IDS[0]]), registry=_registry())
    assert record.script is not None
    assert not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(record.script.source))
    )
    assert f"PACK_IDS = {[_COMMITTED_PACK_IDS[0]]!r}" in record.script.source


def test_generated_replay_script_executes_real_verifier(tmp_path: Path) -> None:
    """Run the generated script against the real committed-pack verifier."""
    record = run_action(_request(), registry=_registry())
    assert record.script is not None
    script_path = tmp_path / record.script.filename
    script_path.write_text(record.script.source, encoding="utf-8")

    completed = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )

    assert completed.returncode == 0, completed.stderr
    assert "replay_verified packs=" in completed.stdout
    assert "artifacts=" in completed.stdout


# --------------------------------------------------------------------------- #
# refused and accepted selections
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("parameters", "reason"),
    [
        ({"unexpected": 1}, "unknown replay parameters"),
        ({"pack_ids": "pack-a"}, "pack_ids must be a sequence"),
        ({"pack_ids": []}, "pack_ids must carry between 1 and 32"),
        ({"pack_ids": ["pack-a"] * 33}, "pack_ids must carry between 1 and 32"),
        ({"pack_ids": ["pack-a", "pack-a"]}, "pack_ids must be unique"),
        ({"pack_ids": ["pack-a", 2]}, "each pack id must be a non-empty string"),
        ({"pack_ids": [True]}, "each pack id must be a non-empty string"),
        ({"pack_ids": [None]}, "each pack id must be a non-empty string"),
        ({"pack_ids": [""]}, "each pack id must be a non-empty string"),
        ({"pack_ids": ["   "]}, "each pack id must be a non-empty string"),
    ],
)
def test_replay_refuses_a_malformed_selection(parameters: dict[str, Any], reason: str) -> None:
    """The plan says what is wrong with the selection."""
    with pytest.raises(ValueError, match=reason):
        preview_action(_request(**parameters), registry=_registry())


def test_replay_plan_covers_all_packs_or_the_sorted_selection() -> None:
    """Without a selection every pack is replayed; a selection is put in order."""
    everything = preview_action(_request(), registry=_registry())
    assert everything.parameters == {"pack_ids": None}
    chosen = preview_action(_request(pack_ids=["b-pack", "a-pack"]), registry=_registry())
    assert chosen.parameters == {"pack_ids": ["a-pack", "b-pack"]}

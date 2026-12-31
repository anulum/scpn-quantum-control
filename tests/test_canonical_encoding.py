# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — shared codec and HAL dependency contracts
"""Exercise typed canonical bytes and the real HAL export without Studio."""

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scpn_quantum_control import canonical_encoding
from scpn_quantum_control.studio_workspace import canonical


@pytest.mark.parametrize(
    ("value", "tagged"),
    [
        (None, "null"),
        (True, "true"),
        (2**64 - 1, '["integer","18446744073709551615"]'),
        (-0.0, '["float64","8000000000000000"]'),
        (["integer", "1"], '["array",["integer","1"]]'),
        ({"β": 1, "a": 2}, '["object",[["a",["integer","2"]],["β",["integer","1"]]]]'),
    ],
)
def test_shared_bytes_and_workspace_api(value: object, tagged: str) -> None:
    """Retain independently declared typed bytes through both public entry points.

    Parameters
    ----------
    value
        Native scalar or structured value admitted by the public codec.
    tagged
        Independent canonical JSON byte oracle.

    """
    expected = ("shared.v1\n" + tagged).encode("utf-8")
    assert canonical_encoding.canonical_bytes("shared.v1", value) == expected
    assert canonical.canonical_bytes("shared.v1", value) == expected
    assert (
        canonical_encoding.canonical_digest("shared.v1", value)
        == hashlib.sha256(expected).hexdigest()
    )
    assert canonical.canonical_digest("shared.v1", value) == hashlib.sha256(expected).hexdigest()
    assert canonical.MAX_DEPTH == canonical_encoding.MAX_DEPTH
    assert canonical.MAX_INTEGER_DIGITS == canonical_encoding.MAX_INTEGER_DIGITS


@pytest.mark.parametrize("value", [float("nan"), b"bytes", {1: "invalid"}, "\udfff"])
def test_shared_refusal_and_workspace_api(value: object) -> None:
    """Keep fail-closed scalar admission identical for HAL and workspace callers.

    Parameters
    ----------
    value
        Actual unsupported canonical value.

    """
    for encode in (canonical_encoding.canonical_bytes, canonical.canonical_bytes):
        with pytest.raises(ValueError):
            encode("shared.v1", value)


def test_hal_profile_projection_keeps_studio_unloaded() -> None:
    """Build the complete native public catalogue in a fresh process without Studio."""
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ, PYTHONPATH=str(root / "src") + os.pathsep + str(root / "oscillatools/src")
    )
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json,sys; "
            "from scpn_quantum_control.hardware.provider_capability_discovery "
            "import build_backend_profiles; "
            "profiles=build_backend_profiles(observed_at='2026-10-03'); "
            "assert not any(name.startswith('scpn_quantum_control.studio') "
            "for name in sys.modules); "
            "print(json.dumps(profiles,ensure_ascii=False))",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    actual = json.loads(process.stdout)
    expected = json.loads((root / "data/studio/backend_profiles.json").read_text())
    assert actual == expected
    assert actual["body"]["no_submit"] is True
    assert len(actual["body"]["profiles"]) == 45


@pytest.mark.parametrize(("key", "wire"), [(0, "0"), (True, "true"), (None, "null"), (1.5, "1.5")])
def test_same_json_value_refuses_key_coercion(key: object, wire: str) -> None:
    """Check both operands and mappings nested inside JSON arrays."""
    compare = canonical_encoding.same_json_value
    for left, right in [
        ({key: 5}, {wire: 5}),
        ({"outer": [({key: 5},)]}, {"outer": [[{wire: 5}]]}),
    ]:
        assert not compare(left, right)
        assert not compare(right, left)
        assert not compare(left, left)


def test_same_json_value_preserves_wire_distinctions() -> None:
    """Preserve JSON arrays, numeric distinctions and refusal of cycles."""
    compare = canonical_encoding.same_json_value
    assert compare(({"x": 2, "y": 3},), [{"y": 3, "x": 2}])
    assert not compare(0.0, -0.0)
    assert not compare(False, 0)
    assert not compare(True, 1)
    assert not compare(1, 1.0)
    assert not compare(math.nan, math.nan)
    cycle: list[object] = []
    cycle.append(cycle)
    assert not compare(cycle, cycle)


@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
def test_a_field_with_a_number_that_is_not_finite_is_refused(number: float) -> None:
    """Name the field when the number stands at any depth, and accept finite trees."""
    canonical_encoding.require_finite_json("metadata", {"rows": [{"value": 0.5}], "note": None})
    refusal = "^metadata must be a tree of JSON values with finite numbers$"
    with pytest.raises(ValueError, match=refusal):
        canonical_encoding.require_finite_json("metadata", {"rows": [{"value": number}]})


def test_a_field_without_a_json_form_is_refused() -> None:
    """Refuse an object and a value that refers to itself."""
    with pytest.raises(TypeError, match="^outputs must be JSON-serialisable$"):
        canonical_encoding.require_finite_json("outputs", {"handle": object()})
    cycle: list[object] = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="^outputs must be a tree of JSON values"):
        canonical_encoding.require_finite_json("outputs", cycle)

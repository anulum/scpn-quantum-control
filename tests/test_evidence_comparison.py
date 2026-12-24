# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — tests for the comparison of committed evidence
"""A record built on another processor agrees; a changed result does not."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from _evidence_records import content_digest

from scpn_quantum_control.evidence_comparison import differences, evidence_file_differences

DIGESTS = ("$.runs[].trajectory_digest",)
ERROR_BOUNDS = {"$.gradient_error": 1e-8}


def sha256(text: str) -> str:
    """Return the SHA-256 digest of a text."""
    return hashlib.sha256(text.encode()).hexdigest()


def record(
    *,
    label: str = "ring",
    score: float = 0.7161935162334205,
    trajectory: str = "this processor",
    source: str = "source",
    gradient_error: object = 2.491207289284994e-11,
) -> dict[str, object]:
    """Build one evidence record with the digest of its own content."""
    content: dict[str, object] = {
        "label": label,
        "runs": [{"score": score, "trajectory_digest": sha256(trajectory)}],
        "source_digest": sha256(source),
        "gradient_error": gradient_error,
    }
    return {**content, "content_digest": content_digest(content)}


def report(payload: dict[str, object], *, label: str = "ring", score: str = "0.716193516") -> str:
    """Render the report that belongs to one record."""
    return (
        "# Evidence of 2026-07-29\n\n"
        f"- Content digest: `{payload['content_digest']}`\n"
        f"- Source digest: `{payload['source_digest']}`\n"
        f"- Score of `{label}`: {score}\n"
        f"- Largest gradient error: {payload['gradient_error']:.3e}\n"
    )


def compare(
    folder: Path, committed: dict[str, object], markdown: str, fresh: dict[str, object]
) -> list[str]:
    """Commit one record with its report and compare both with a fresh build."""
    json_path, markdown_path = folder / "evidence.json", folder / "evidence.md"
    json_path.write_text(json.dumps(committed, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown, encoding="utf-8")
    return evidence_file_differences(
        json_path,
        markdown_path,
        json_text=json.dumps(fresh, indent=2) + "\n",
        markdown_text=report(fresh),
        digests=DIGESTS,
        error_bounds=ERROR_BOUNDS,
    )


@pytest.mark.parametrize(
    ("committed", "fresh", "expected"),
    [
        (0.1 + 1e-12, 0.1, []),
        (1, 1.0, []),
        (0.2, 0.1, ["$: 0.2 is outside the budget of 0.1"]),
        (True, 1.0, ["$: True is outside the budget of 1.0"]),
        ("0.1", 0.1, ["$: '0.1' != 0.1"]),
        ({"a": 1}, {"b": 1}, ["$: keys ['a'] != ['b']"]),
        ([1], [1, 2], ["$: length 1 != 2"]),
        ({"a": [1, "x"]}, {"a": [1, "y"]}, ["$.a[1]: 'x' != 'y'"]),
        ({"a": [0.5, 2]}, {"a": [0.5, 2]}, []),
    ],
    ids=[
        "within-budget",
        "integer-for-float",
        "outside-budget",
        "bool-for-float",
        "text-for-float",
        "keys",
        "length",
        "nested",
        "equal",
    ],
)
def test_differences_name_every_departure(
    committed: object, fresh: object, expected: list[str]
) -> None:
    """Floats compare within the frozen budget; everything else exactly.

    Parameters
    ----------
    committed
        Committed value.
    fresh
        Freshly built value.
    expected
        Messages the comparison must produce.

    """
    assert differences(committed, fresh) == expected


def test_equal_files_agree(tmp_path: Path) -> None:
    """The same bytes agree without a further look."""
    assert compare(tmp_path, record(), report(record()), record()) == []


def test_a_build_of_another_processor_agrees(tmp_path: Path) -> None:
    """Last bits, run digests and the size of the rounding noise may differ."""
    committed = record(
        score=0.7161935162334207, trajectory="another processor", gradient_error=4.18e-10
    )
    assert committed["content_digest"] != record()["content_digest"]
    markdown = report(committed, score="0.716193517")
    assert compare(tmp_path, committed, markdown, record()) == []


@pytest.mark.parametrize(
    ("committed", "message"),
    [
        (record(score=0.7161936), "$.runs[0].score: 0.7161936 is outside the budget"),
        (record(label="path"), "$.label: 'path' != 'ring'"),
        (record(source="another source"), "$.source_digest: "),
        (record(gradient_error=1.1e-8), "$.gradient_error: 1.1e-08 is not an error of at most"),
        (record(gradient_error=-1e-12), "$.gradient_error: -1e-12 is not an error of at most"),
        (record(gradient_error=True), "$.gradient_error: True is not an error of at most"),
        (
            {**record(), "runs": [{"score": 0.7161935162334205, "trajectory_digest": "none"}]},
            "$.runs[0].trajectory_digest: 'none' and ",
        ),
        (
            {**record(), "content_digest": sha256("other")},
            "$.content_digest: it is not the digest",
        ),
    ],
    ids=[
        "number-beyond-the-budget",
        "label",
        "digest-of-an-exact-source",
        "error-above-its-bound",
        "negative-error",
        "truth-value-for-an-error",
        "text-for-a-digest",
        "digest-of-other-content",
    ],
)
def test_a_changed_record_is_named(
    tmp_path: Path, committed: dict[str, object], message: str
) -> None:
    """Every change that no processor explains is reported with its place."""
    found = compare(tmp_path, committed, report(committed), record())
    assert len(found) == 1
    assert found[0].startswith(f"{tmp_path / 'evidence.json'}: {message}")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("`ring`", "`path`", "the text differs outside its numbers"),
        (
            "0.716193516",
            "0.7161936",
            "0.7161936 is neither 0.716193516 nor the number of the record",
        ),
        ("2.491e-11", "2.492e-11", "2.492e-11 is neither 2.491e-11 nor the number of the record"),
        (sha256("source"), sha256("other"), f"{sha256('other')} is not the digest of the record"),
    ],
    ids=["text", "number", "small-error", "digest"],
)
def test_a_changed_report_is_named(tmp_path: Path, old: str, new: str, message: str) -> None:
    """The report must say what its record says."""
    markdown = report(record())
    assert old in markdown
    found = compare(tmp_path, record(), markdown.replace(old, new), record())
    assert found == [f"{tmp_path / 'evidence.md'}: {message}"]


def test_a_report_with_the_digest_of_the_fresh_build_is_named(tmp_path: Path) -> None:
    """A report carries the digest of its own record, not that of a later build."""
    committed = record(trajectory="another processor")
    fresh = str(record()["content_digest"])
    markdown = report(committed).replace(str(committed["content_digest"]), fresh)
    found = compare(tmp_path, committed, markdown, record())
    assert found == [f"{tmp_path / 'evidence.md'}: {fresh} is not the digest of the record"]


def test_unreadable_files_do_not_agree(tmp_path: Path) -> None:
    """A missing file and a file that is not JSON fail."""
    json_path, markdown_path = tmp_path / "evidence.json", tmp_path / "evidence.md"

    def found() -> list[str]:
        return evidence_file_differences(
            json_path, markdown_path, json_text="{}\n", markdown_text="\n"
        )

    assert [message.partition(":")[0] for message in found()] == ["unreadable"]
    json_path.write_text("not JSON", encoding="utf-8")
    markdown_path.write_text("\n", encoding="utf-8")
    assert [message.partition(":")[0] for message in found()] == ["unreadable"]


def test_an_allowance_holds_only_at_its_place() -> None:
    """A field of the same name elsewhere is compared exactly."""
    old, new = sha256("old"), sha256("new")
    committed = {"runs": [{"digest": old}, {"digest": old}], "digest": old}
    fresh = {"runs": [{"digest": new}, {"digest": new}], "digest": new}
    assert differences(committed, fresh, digests=("$.runs[].digest",)) == [
        f"$.digest: {old!r} != {new!r}"
    ]

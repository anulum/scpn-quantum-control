#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Commit trailer verifier
"""Verify commit-message hygiene.

Two roles:

1. **commit-msg hook** — invoked with a single path argument (the file
   holding the pending commit message). Used by pre-commit to block
   local commits that omit `Seat` / `Authored by` trailers or that
   include any of the banned quality / slop words in the commit subject.

2. **CI auditor** — invoked without arguments. Walks every commit
   from `v0.9.6..HEAD` (the first public tag whose post-rule history is
   clean) and reports violations. Exits non-zero if any are found. Use
   in a weekly CI job rather than on every PR so that historical debt is
   visible but not a merge gate.

Use ``--strict --range BASE..HEAD`` for introduced commits: this applies the
same seat and sole-authorship rules as the hook, regardless of commit dates,
and does not honour historical exemptions. The default historical audit does
not certify these newer checks. An explicit nonempty range is required for
strict mode so a mistyped invocation cannot silently audit a different scope.

Internal coordination identifiers stay in the private coordination records.
Outside its ``Seat:`` and authorship lines, a new message may not name an agent
seat identifier, a coordination record, the internal reviewer or a hub event
citation. A record name is matched by its shape, so a new record prefix needs
no list update: a capitalised prefix of one or more segments joined by ``_``,
then ``_`` and a dashed date (``2026-11-18``) or a compact UTC stamp
(``20261118T181923Z``). This is the shared commit body policy, version 2
(``commit-body-policy-v2``).

- The hook applies it to every new message, including lines that start with
  ``#``: ``git commit -F`` keeps such lines in the commit.
- The strict audit applies it to a commit only when that commit's own copy of
  this tool carries the marker. History published before the rule therefore
  stays valid, and later history cannot drop the rule by backdating.
- The historical audit does not apply it.
- Planning codes are not matched. Their set changes with every programme, so
  keeping them out of public messages is left to the review before each commit.

The rules mirror `feedback_branding_headers`,
`feedback_no_internal_quality_labels`, and
`feedback_anti_slop_policy`. When those rules change, update the
constants below and bump this file's version comment.

The historical debt from 2026-04-17 — seven Dependabot squash merges
merged without `Co-Authored-By` (`2a7d604`, `001d30b`, `8ce9324`,
`0a9dfbd`, `a93874a`, `57b05cf`, `cb2b1fe`) — is recorded in
`HISTORICAL_EXEMPT_SHAS` so the CI auditor does not re-report it.
The same set also records any later immutable protected-branch merge
that cannot be rewritten without violating branch protection.
"""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404
import sys
from datetime import datetime
from pathlib import Path

# Required authorship line in every new commit message. This is deliberately
# not a Git `Co-Authored-By` trailer; the project policy is forward-only from
# AUTHORSHIP_POLICY_EFFECTIVE_UTC and historical trailers remain accepted only
# for commits whose immutable commit timestamp predates that boundary.
REQUIRED_AUTHORSHIP_LINE = "Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)"
AUTHORSHIP_POLICY_EFFECTIVE_UTC = datetime.fromisoformat("2026-05-31T21:46:25+00:00")
LEGACY_COAUTHOR_TRAILER_RE = re.compile(
    r"^Co-Authored-By:\s+Arcane Sapience\s+<protoscience@anulum\.li>\s*$",
    re.MULTILINE,
)
SEAT_TRAILER_RE = re.compile(r"^Seat:\s+([A-Za-z0-9][A-Za-z0-9_-]{0,63})\s*$")
SEAT_TRAILER_PREFIX_RE = re.compile(r"^\s*Seat:")
# Fleet BROADCAST 2026-07-07: Seat IDs are vendor-neutral bare suffixes only.
# Prefix forms (claude-fcb0, grok-a7f3, …) and bare vendor tokens (grok, claude)
# are forbidden — commit messages are public surfaces.
FORBIDDEN_SEAT_PREFIXES = (
    "claude-",
    "codex-",
    "gemini-",
    "grok-",
    "kimi-",
    "openai-",
    "anthropic-",
    "xai-",
)
FORBIDDEN_SEAT_IDS = frozenset(
    {
        "claude",
        "codex",
        "gemini",
        "grok",
        "kimi",
        "openai",
        "anthropic",
        "xai",
    }
)

# A commit message is a public surface, so no trailer may attribute the work to
# a vendor or model identity (BROADCAST_2026-04-17 agent-name hygiene, and the
# single-authorship-line rule). Agent harnesses append these automatically —
# `Co-Authored-By: <model> <noreply@vendor>` and `<Vendor>-Session: <url>` are
# the two shapes seen in practice — so the check is on the trailer shape rather
# than on one vendor's wording. The project's legacy trailer is not vendor
# attribution, but strict sole-authorship checking independently rejects it.
VENDOR_ATTRIBUTION_TOKENS = tuple(sorted(FORBIDDEN_SEAT_IDS | {"chatgpt", "copilot"}))
TRAILER_SHAPED_LINE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*:\s")

# Internal identifiers a message may not carry, each with the label it is reported
# under. These are the shapes of the shared commit body policy, version 2.
SEAT_IDENTIFIER_VENDORS = ("claude", "codex", "grok", "gemini", "kimi", "qwen", "llama")
INTERNAL_REVIEWER_NAME = "RIGOR"
IDENTIFIER_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "agent seat identifier",
        re.compile(
            r"\b(?:" + "|".join(SEAT_IDENTIFIER_VENDORS) + r")-[0-9a-f]{4,}\b", re.IGNORECASE
        ),
    ),
    (
        "coordination record name",
        re.compile(
            r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]*(?:_[A-Z][A-Z0-9]*)*"
            r"_(?:\d{4}-\d{2}-\d{2}(?:T\d{4,6}Z?)?|\d{8}T\d{4,6}Z?)"
        ),
    ),
    ("internal reviewer name", re.compile(r"\b" + INTERNAL_REVIEWER_NAME + r"\b")),
    ("hub event citation", re.compile(r"\b(?:hub|event|seq)\s+#?\d{5,}\b", re.IGNORECASE)),
)
# The strict audit applies IDENTIFIER_RULES to a commit only when that commit's own
# copy of this tool, at TOOL_REPOSITORY_PATH, contains this exact marker text.
IDENTIFIER_POLICY_MARKER = "commit-body-policy-v2"
TOOL_REPOSITORY_PATH = "tools/check_commit_trailers.py"

# Banned tokens per `feedback_no_internal_quality_labels` and
# `feedback_anti_slop_policy`. Case-insensitive whole-word match.
# Domain-technical uses (e.g. "STRONG correlation" in statistics)
# still appear in code/docs — but NOT in commit subjects, where the
# words would read as self-praise. Exempt specific historical
# wordings only if there is no alternative phrasing that keeps the
# technical meaning.
BANNED_WORDS = [
    "elite",
    "Elite",
    "SUPERIOR",
    "Superior",
    "ETALON",
    "Etalon",
    "comprehensive",
    "Comprehensive",
    "robust",
    "Robust",
    "leveraging",
    "Leveraging",
    "world-class",
    "World-Class",
    "best-in-class",
    "Best-in-Class",
]
BANNED_WORDS_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in BANNED_WORDS) + r")\b")

# Commits that predate these rules and cannot be retroactively amended
# without destructive force-push on a published branch. Do not add new
# SHAs here without an explicit waiver in the audit index.
HISTORICAL_EXEMPT_SHAS: frozenset[str] = frozenset(
    {
        # 2026-04-17: seven Dependabot PRs squash-merged without
        # Co-Authored-By. Documented in the internal gap audit.
        "2a7d604",
        "001d30b",
        "8ce9324",
        "0a9dfbd",
        "a93874a",
        "57b05cf",
        "cb2b1fe",
        # 2026-05-12: Dependabot coverage squash merge landed through
        # protected branch UI without the required trailer; branch protection
        # blocks retroactive repair by force-push.
        "4bbcc87",
        # 2026-05-18: five Dependabot squash merges were created through
        # the protected branch UI with a literal escaped "\n\n" before the
        # trailer, so Git did not parse a real authorship line.
        # Force-amending them would rewrite published main history; the
        # waiver is recorded in docs/internal/AUDIT_INDEX.md.
        "d07a7ea",
        "5f4df4a",
        "57b6545",
        "d44bad7",
        "9e70460",
        # Pre-2026-04-17 commits whose subjects used banned words
        # ("comprehensive", "robust", "elite") before
        # `feedback_no_internal_quality_labels` + the anti-slop hook
        # were added. Force-amending them would rewrite published
        # history of `v0.9.5`; the subjects are frozen as historical.
        "04bd5aa",  # "comprehensive v0.9.5 update"
        "5fe9998",  # "robust counts extraction"
        "b97d5fb",  # "elite docs"
        # 2026-07-01: the actions/cache 4.2.4->6.1.0 Dependabot PR (#117)
        # was squash-merged with the auto-generated GitHub message, which
        # omitted the required authorship line. `main` has
        # `allow_force_pushes` disabled, so the merge commit cannot be
        # amended without a destructive, protection-defeating rewrite under
        # a live co-agent. Recorded as immutable debt; the remaining
        # Dependabot merges pass the trailer via `--body`. Waiver in
        # docs/internal/AUDIT_INDEX.md.
        "9bf247c",  # "build(deps): bump actions/cache from 4.2.4 to 6.1.0 (#117)"
        # 2026-05-20: five roadmap/readiness-gate commits (S7–S11) were
        # authored before the local authorship-trailer hook was armed on
        # this workstation. They are already on protected `main`, which
        # disallows the force-push that retroactive repair would require.
        "cc15eb0",  # "Add S7 logical DLA parity roadmap gate"
        "03c4aef",  # "Add S8 adaptive branching readiness gate"
        "b9cb117",  # "Add S9 quantum thermodynamics readiness gate"
        "261074d",  # "Add S10 analog-native readiness gate"
        "c542990",  # "Add S11 quantum sensing readiness gate"
        # 2026-05-25/26: ten Dependabot squash merges (#79–#86 plus Rust
        # crate bumps) landed through the protected-branch UI without the
        # trailer.
        "adfd598",  # "Bump actions/stale 10.2.0 -> 10.3.0 (#84)"
        "ce098dd",  # "Bump codecov/codecov-action 6.0.0 -> 6.0.1 (#79)"
        "fda13e6",  # "Bump github/codeql-action 4.35.5 -> 4.36.0 (#83)"
        "34af5fd",  # "Bump pip-audit 2.9.0 -> 2.10.0 (#80)"
        "9d232e5",  # "Bump pydantic-settings 2.14.0 -> 2.14.1 (#82)"
        "3f360a6",  # "Bump qiskit-ibm-runtime 0.46.1 -> 0.47.0 (#81)"
        "6dfd700",  # "Bump reqwest 0.12.28 -> 0.13.3"
        "093457e",  # "Bump ruff 0.15.12 -> 0.15.14 (#86)"
        "cf5c069",  # "Bump serde_json 1.0.149 -> 1.0.150"
        "908e340",  # "Bump mypy 1.20.1 -> 2.1.0 (#85)"
        # 2026-06-15: seven build(deps) Dependabot squash merges without
        # the trailer (protected-branch UI).
        "b87216d",  # "build(deps): bump chrono to 0.4.45"
        "9d4e6cf",  # "build(deps): bump codecov-action to 7.0.0"
        "b233a8c",  # "build(deps): bump github/codeql-action to 4.36.2"
        "c0c3fb6",  # "build(deps): bump requests to 2.34.2"
        "2858406",  # "build(deps): bump sc-neurocore to 3.15.33"
        "6c4c85a",  # "build(deps-dev): bump ruff to 0.15.16"
        "001682c",  # "build(deps-dev): bump structlog to 26.1.0"
        # 2026-07-07: `fix: repair ci gate drift` predates a trailer-hook
        # re-arm; already on `main`, unamendable under a live co-agent.
        "2fd17e6",  # "fix: repair ci gate drift"
        # 2026-07-14: the setuptools 83.0.0 revert was created with
        # `git revert --no-edit`, which does not carry the trailer;
        # forward-fixed here rather than by rewriting pushed history.
        "9af0b25",  # Revert "build(deps): bump setuptools 81.0.0 -> 83.0.0"
        # 2026-07-28: GitHub created the protected-main merge for PR #183
        # without the required authorship line. The later empty attestation
        # records provenance but cannot satisfy this per-commit audit.
        "2ff0114",  # "fix(ci): reconcile link and dependency drift (#183)"
        # 2026-08-31: three direct protected-main CI coverage fix-forwards were
        # committed with shell-escaped body text, omitting the authorship line.
        # Force-push is disabled; the exact immutable-debt waiver is recorded
        # in docs/internal/AUDIT_INDEX.md.
        "af96351",  # "test(ci): close modularity audit branch coverage"
        "ea9adea",  # "test(ci): exercise remaining modularity branches"
        "43f0c93",  # "test(ci): cover modularity CLI entrypoint"
    }
)


def _has_required_authorship_line(msg: str) -> bool:
    """Return True when the exact required authorship line is present."""
    return any(line.strip() == REQUIRED_AUTHORSHIP_LINE for line in msg.splitlines())


def _vendor_attribution_violations(msg: str) -> list[str]:
    """Return violations for trailer lines that attribute the work to a vendor.

    Parameters
    ----------
    msg : str
        The full commit message.

    Returns
    -------
    list[str]
        One entry per offending line, empty when the message is clean.

    """
    violations: list[str] = []
    for line in msg.splitlines():
        stripped = line.strip()
        if not TRAILER_SHAPED_LINE_RE.match(stripped):
            continue
        if LEGACY_COAUTHOR_TRAILER_RE.match(stripped):
            continue
        if SEAT_TRAILER_PREFIX_RE.match(stripped):
            continue  # the seat trailer has its own dedicated check
        lowered = stripped.lower()
        hit = next((token for token in VENDOR_ATTRIBUTION_TOKENS if token in lowered), None)
        if hit is not None:
            violations.append(f"vendor attribution trailer is forbidden ({hit}): {stripped!r}")
    return violations


def _seat_trailer_violations(msg: str) -> list[str]:
    """Return violations for the forward-only agent seat trailer."""
    lines = msg.splitlines()
    seat_indices = [
        index for index, line in enumerate(lines) if SEAT_TRAILER_PREFIX_RE.match(line)
    ]
    if not seat_indices:
        return ["missing `Seat: <seat-id>` trailer"]
    violations: list[str] = []
    if len(seat_indices) != 1:
        violations.append("expected exactly one `Seat: <seat-id>` trailer")
        return violations

    seat_index = seat_indices[0]
    seat_line = lines[seat_index].strip()
    match = SEAT_TRAILER_RE.match(seat_line)
    if match is None:
        violations.append("invalid `Seat: <seat-id>` trailer")
        return violations

    seat_id = match.group(1).lower()
    if any(seat_id.startswith(prefix) for prefix in FORBIDDEN_SEAT_PREFIXES):
        violations.append("vendor-prefixed `Seat:` trailer is forbidden")
    elif seat_id in FORBIDDEN_SEAT_IDS:
        violations.append("vendor-token `Seat:` trailer is forbidden")

    authorship_indices = [
        index for index, line in enumerate(lines) if line.strip() == REQUIRED_AUTHORSHIP_LINE
    ]
    if len(authorship_indices) == 1:
        authorship_index = authorship_indices[0]
        between = lines[seat_index + 1 : authorship_index]
        if seat_index >= authorship_index or any(line.strip() for line in between):
            violations.append("`Seat:` trailer must immediately precede the authorship line")
    return violations


def _identifier_violations(msg: str) -> list[str]:
    """Return one violation per kind of internal identifier the message names.

    Parameters
    ----------
    msg : str
        The full commit message. The ``Seat:`` trailer and the authorship line
        are left out, because their own rules check them.

    Returns
    -------
    list[str]
        ``"<label> in the message: <names>"`` for each rule that matches, each
        name listed once in the order it first appears.

    """
    text = "\n".join(
        line
        for line in msg.splitlines()
        if not SEAT_TRAILER_PREFIX_RE.match(line) and line.strip() != REQUIRED_AUTHORSHIP_LINE
    )
    violations: list[str] = []
    for label, pattern in IDENTIFIER_RULES:
        found = list(dict.fromkeys(match.group(0) for match in pattern.finditer(text)))
        if found:
            violations.append(f"{label} in the message: {', '.join(found)}")
    return violations


def _message_violations(
    msg: str,
    check_body_banned: bool = False,
    allow_legacy_trailer: bool = False,
    require_seat_trailer: bool = False,
    check_vendor_attribution: bool = False,
    check_identifiers: bool = False,
) -> list[str]:
    """Return a list of violations for this commit message.

    When `check_body_banned` is False (the default for the commit-msg
    hook and the CI auditor), banned words are only matched in the
    subject line (first non-empty line). That is where self-praise or
    slop would read as a tone failure; the body often cites banned
    words in the course of removing them, which is legitimate.

    `check_vendor_attribution` also enforces sole authorship. The hook and
    strict CI mode enable it; historical compatibility mode does not certify
    these forward checks or waive previously recorded attribution debt.

    `check_identifiers` refuses internal coordination identifiers anywhere
    outside the seat and authorship lines (commit body policy, version 2). The
    hook enables it for every new message; the strict audit enables it per
    commit when that commit's own copy of this tool carries the policy marker.
    """
    violations: list[str] = []
    has_current_line = _has_required_authorship_line(msg)
    has_legacy_line = bool(LEGACY_COAUTHOR_TRAILER_RE.search(msg))
    if not has_current_line and not (allow_legacy_trailer and has_legacy_line):
        violations.append(f"missing `{REQUIRED_AUTHORSHIP_LINE}` authorship line")
    if require_seat_trailer:
        violations.extend(_seat_trailer_violations(msg))
    if check_vendor_attribution:
        if sum(line.strip() == REQUIRED_AUTHORSHIP_LINE for line in msg.splitlines()) > 1:
            violations.append("exactly one authorship line is required")
        if re.search(r"^\s*Co-Authored-By:", msg, re.MULTILINE | re.IGNORECASE):
            violations.append("additional Co-Authored-By trailers are forbidden")
        violations.extend(_vendor_attribution_violations(msg))
    if check_identifiers:
        violations.extend(_identifier_violations(msg))
    # Extract subject line (Keep a Changelog / Conventional Commits)
    subject = next((line for line in msg.splitlines() if line.strip()), "")
    scope = msg if check_body_banned else subject
    matches = BANNED_WORDS_RE.findall(scope)
    if matches:
        seen: set[str] = set()
        unique: list[str] = []
        for match in matches:
            if match in seen:
                continue
            seen.add(match)
            unique.append(match)
        where = "message" if check_body_banned else "subject"
        violations.append(f"banned word(s) in {where}: {', '.join(unique)}")
    return violations


def _commit_msg_hook(path: Path) -> int:
    """Run the forward-only commit-message hook against one message file."""
    msg = path.read_text(encoding="utf-8")
    violations = _message_violations(
        msg,
        require_seat_trailer=True,
        check_vendor_attribution=True,
        check_identifiers=True,
    )
    if violations:
        print("Commit message rejected:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        print(file=sys.stderr)
        print(
            "Fix the message and retry. For Dependabot squash merges, use",
            file=sys.stderr,
        )
        print(
            (
                '  gh pr merge <N> --squash --body "$(gh pr view <N> '
                "--json body -q .body)\\n\\nSeat: <seat-id>\\n\\n"
                f'{REQUIRED_AUTHORSHIP_LINE}"'
            ),
            file=sys.stderr,
        )
        return 1
    return 0


DEFAULT_AUDIT_RANGE = "v0.9.6..HEAD"


def _run_git(git: str, repository: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a git command in ``repository`` without shell expansion."""
    return subprocess.run(  # nosec B603
        [git, "-C", str(repository), *args],
        capture_output=True,
        text=True,
        check=True,
        shell=False,
    )


def _tool_copy_carries_identifier_policy(git: str, repository: Path, sha: str) -> bool:
    """Return whether ``sha``'s own copy of this tool carries the identifier policy.

    Parameters
    ----------
    git : str
        Path of the git executable.
    repository : pathlib.Path
        The audited repository.
    sha : str
        The audited commit.

    Returns
    -------
    bool
        True when the commit's tree holds this tool and its text contains
        ``IDENTIFIER_POLICY_MARKER``; False when the tool is absent from that
        tree or predates the marker.

    """
    try:
        copy = _run_git(git, repository, "show", f"{sha}:{TOOL_REPOSITORY_PATH}")
    except subprocess.CalledProcessError:
        return False
    return IDENTIFIER_POLICY_MARKER in copy.stdout


def audit_range(
    range_spec: str = DEFAULT_AUDIT_RANGE,
    *,
    strict: bool = False,
    repository: Path = Path(),
    exempt: frozenset[str] = HISTORICAL_EXEMPT_SHAS,
) -> int:
    """Audit an explicit revision set under strict or historical message policy.

    Parameters
    ----------
    range_spec : str
        Revisions to audit, as ``git rev-list`` takes them.
    strict : bool
        Apply the complete policy and ignore the exemptions.
    repository : pathlib.Path
        The audited repository; the working directory unless given.
    exempt : frozenset of str
        Abbreviated commits whose message cannot be corrected any more.

    Returns
    -------
    int
        0 without violations, 1 with violations, 2 when nothing could be audited.

    """
    # Pipe the SHAs through a second git call that fetches each
    # message cleanly — avoids the newline-quoting pitfalls of
    # `git log --format=%B` piped through a single invocation.
    git = shutil.which("git")
    if git is None:
        print("git executable unavailable", file=sys.stderr)
        return 2
    try:
        sha_result = _run_git(git, repository, "rev-list", range_spec)
    except subprocess.CalledProcessError as exc:
        print(f"git rev-list failed: {exc.stderr}", file=sys.stderr)
        return 2
    shas = [line.strip() for line in sha_result.stdout.splitlines() if line.strip()]
    if strict and not shas:
        print("strict audit requires a nonempty commit range", file=sys.stderr)
        return 2
    fails: list[str] = []
    exempt_hits: list[str] = []
    identifier_checked = 0
    for sha in shas:
        short = sha[:7]
        if not strict and short in exempt:
            exempt_hits.append(short)
            continue
        msg_result = _run_git(git, repository, "log", "-1", "--format=%B", sha)
        date_result = _run_git(git, repository, "log", "-1", "--format=%cI", sha)
        committed_at = datetime.fromisoformat(date_result.stdout.strip())
        check_identifiers = strict and _tool_copy_carries_identifier_policy(git, repository, sha)
        identifier_checked += check_identifiers
        violations = _message_violations(
            msg_result.stdout,
            allow_legacy_trailer=not strict and committed_at < AUTHORSHIP_POLICY_EFFECTIVE_UTC,
            require_seat_trailer=strict,
            check_vendor_attribution=strict,
            check_identifiers=check_identifiers,
        )
        if violations:
            fails.append(f"{short}: {'; '.join(violations)}")
    print(f"Audited {len(shas)} commits in {range_spec}")
    print(
        "  Policy: strict" if strict else "  Policy: historical (seat/vendor checks not certified)"
    )
    if strict:
        print(
            f"  Identifier rule ({IDENTIFIER_POLICY_MARKER}): {identifier_checked} commits "
            "whose own tool copy carries it"
        )
    print(f"  Exempt (historical debt): {len(exempt_hits)}")
    print(f"  Violations: {len(fails)}")
    for f in fails:
        print(f"  - {f}")
    return 1 if fails else 0


def main(argv: list[str]) -> int:
    """Validate commit message trailers for the configured revision range."""
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        return 0
    if "--strict" in argv and "--range" not in argv:
        print("--strict requires an explicit --range", file=sys.stderr)
        return 2
    if "--audit" in argv or "--range" in argv:
        range_spec = DEFAULT_AUDIT_RANGE
        if "--range" in argv:
            idx = argv.index("--range")
            if idx + 1 < len(argv):
                range_spec = argv[idx + 1]
            else:
                print("--range requires a revision expression", file=sys.stderr)
                return 2
        if not range_spec.strip() or range_spec.startswith("--"):
            print("--range requires a revision expression", file=sys.stderr)
            return 2
        if "--strict" in argv:
            return audit_range(range_spec, strict=True)
        return audit_range(range_spec)
    if len(argv) >= 2:
        # commit-msg hook: first arg is path to message file
        return _commit_msg_hook(Path(argv[1]))
    # No args: default to CI audit mode
    return audit_range(DEFAULT_AUDIT_RANGE)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

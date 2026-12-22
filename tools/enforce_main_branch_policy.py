#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Main-branch-only Git policy
"""Enforce SCPN-QUANTUM-CONTROL's main-branch-only Git workflow.

The repository policy is intentionally stricter than normal Git collaboration:
local branches other than ``main`` must not be created or updated, and pushes
may only update ``main`` or delete non-main branches during cleanup. A
``reference-transaction`` hook blocks local branch creation/update before the
ref is written; the pre-push entry blocks accidental remote branch publication.
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ZERO_OID = "0" * 40
MAIN_REF = "refs/heads/main"
RefOidResolver = Callable[[str], str | None]
RefPruneVerifier = Callable[[str, str], bool]
FORBIDDEN_AGENTIC_TOKENS = (
    "agent",
    "codex",
    "copilot",
    "cursor",
    "devin",
    "fable",
    "gemini",
    "gpt",
    "llm",
    "openai",
    "windsurf",
)


@dataclass(frozen=True)
class BranchPolicyFinding:
    """One branch-policy decision emitted by a Git hook adapter."""

    ref: str
    reason: str


def is_agentic_branch_name(ref: str) -> bool:
    """Return whether ``ref`` contains a forbidden agentic branch token."""
    branch_name = ref.removeprefix("refs/heads/").lower()
    return any(token in branch_name for token in FORBIDDEN_AGENTIC_TOKENS)


def _is_branch_deletion(old_oid: str, new_oid: str) -> bool:
    """Return whether a reference transaction deletes a local branch."""
    return new_oid == ZERO_OID


def _is_branch_update(new_oid: str) -> bool:
    """Return whether a reference transaction keeps a branch alive."""
    return new_oid != ZERO_OID


def _is_existing_ref_lock(
    *,
    old_oid: str,
    new_oid: str,
    ref: str,
    ref_oid_resolver: RefOidResolver | None,
) -> bool:
    """Return whether Git is locking an existing ref without changing it.

    Git may report a zero ``old_oid`` for force-style reference transactions
    even when the ref already exists. During branch deletion this lock can
    precede the actual all-zero delete transaction. The guard allows only the
    exact no-op lock where the current ref already resolves to ``new_oid``; new
    branches and branch moves still fail.
    """
    if old_oid != ZERO_OID or new_oid == ZERO_OID or ref_oid_resolver is None:
        return False
    return ref_oid_resolver(ref) == new_oid


def evaluate_reference_transaction(
    lines: Iterable[str],
    state: str,
    ref_oid_resolver: RefOidResolver | None = None,
    ref_prune_verifier: RefPruneVerifier | None = None,
) -> tuple[BranchPolicyFinding, ...]:
    """Evaluate ``reference-transaction`` hook input lines."""
    if state != "prepared":
        return ()
    findings: list[BranchPolicyFinding] = []
    for raw_line in lines:
        parts = raw_line.strip().split()
        if len(parts) != 3:
            continue
        old_oid, new_oid, ref = parts
        if not ref.startswith("refs/heads/"):
            continue
        if ref == MAIN_REF and _is_branch_update(new_oid):
            continue
        if ref == MAIN_REF:
            if (
                old_oid != ZERO_OID
                and ref_prune_verifier is not None
                and ref_prune_verifier(ref, old_oid)
            ):
                continue
            findings.append(BranchPolicyFinding(ref=ref, reason="main branch may not be deleted"))
            continue
        if _is_branch_deletion(old_oid, new_oid):
            continue
        if _is_existing_ref_lock(
            old_oid=old_oid,
            new_oid=new_oid,
            ref=ref,
            ref_oid_resolver=ref_oid_resolver,
        ):
            continue
        if is_agentic_branch_name(ref):
            reason = "agentic branch names are forbidden and only main may be updated"
        else:
            reason = "local branches are forbidden; commit on main only"
        findings.append(BranchPolicyFinding(ref=ref, reason=reason))
    return tuple(findings)


def evaluate_pre_push(lines: Iterable[str]) -> tuple[BranchPolicyFinding, ...]:
    """Evaluate pre-push hook input lines."""
    findings: list[BranchPolicyFinding] = []
    for raw_line in lines:
        parts = raw_line.strip().split()
        if len(parts) != 4:
            continue
        local_ref, local_oid, remote_ref, _remote_oid = parts
        if local_oid == ZERO_OID:
            if remote_ref == MAIN_REF:
                findings.append(
                    BranchPolicyFinding(
                        ref=remote_ref,
                        reason="main branch may not be deleted",
                    )
                )
            continue
        if remote_ref == MAIN_REF and local_ref == MAIN_REF:
            continue
        if remote_ref.startswith("refs/heads/") or local_ref.startswith("refs/heads/"):
            if is_agentic_branch_name(remote_ref) or is_agentic_branch_name(local_ref):
                reason = "agentic branch names must not be pushed"
            else:
                reason = "only refs/heads/main may be pushed"
            findings.append(BranchPolicyFinding(ref=remote_ref, reason=reason))
    return tuple(findings)


def render_findings(findings: Sequence[BranchPolicyFinding]) -> str:
    """Render findings for Git hook stderr output."""
    lines = ["SCPN-QUANTUM-CONTROL branch policy violation:"]
    for finding in findings:
        lines.append(f"- {finding.ref}: {finding.reason}")
    return "\n".join(lines)


def _git() -> str:
    """Return the path of the git executable."""
    located = shutil.which("git")
    if located is None:
        raise RuntimeError("git executable was not found on PATH")
    return located


def _repo_root() -> Path:
    """Return the current Git worktree root."""
    completed = subprocess.run(  # nosec B603
        [_git(), "rev-parse", "--show-toplevel"],
        capture_output=True,
        check=True,
        text=True,
    )
    return Path(completed.stdout.strip()).resolve(strict=True)


def _git_path(repo_root: Path, path: str) -> Path:
    """Return Git's resolved path for a repository-managed file."""
    completed = subprocess.run(  # nosec B603
        [_git(), "-C", str(repo_root), "rev-parse", "--git-path", path],
        capture_output=True,
        check=True,
        text=True,
    )
    resolved = Path(completed.stdout.strip())
    if not resolved.is_absolute():
        resolved = repo_root / resolved
    return resolved.resolve()


def _current_ref_oid(ref: str) -> str | None:
    """Return the currently stored object ID for ``ref`` when it exists."""
    completed = subprocess.run(  # nosec B603
        [_git(), "rev-parse", "--verify", "--quiet", ref],
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        return None
    oid = completed.stdout.strip().splitlines()
    if not oid:
        return None
    return oid[0]


def _is_packed_ref_prune(ref: str, old_oid: str) -> bool:
    """Verify that a loose-ref removal preserves an identical packed ref.

    Git's files backend locks packed-refs for real deletion, even if no packed
    copy exists. Packing has already published and unlocked the packed copy
    before pruning a loose ref. Require that copy and an absent packed lock;
    checking only the currently resolved OID would also allow real deletion.
    Unavailable or unexpected storage fails closed. This is a files-backend
    storage check, not permission to delete main or a hook bypass token.
    """
    try:
        return packed_copy_is_settled(_git_path(Path.cwd(), "packed-refs"), ref, old_oid)
    except (OSError, UnicodeError, subprocess.CalledProcessError, RuntimeError):
        return False


def packed_copy_is_settled(packed: Path, ref: str, oid: str) -> bool:
    """Return whether an unlocked packed-refs file holds ``ref`` once, at ``oid``.

    Parameters
    ----------
    packed
        The packed-refs file of the repository.
    ref
        Full reference name.
    oid
        Object ID the packed copy must have.

    Returns
    -------
    bool
        False while the lock exists, also when it appears during the reading.

    Raises
    ------
    OSError
        If the file cannot be read.
    UnicodeError
        If the file is not ASCII.

    """
    lock = packed.with_name("packed-refs.lock")
    if lock.exists():
        return False
    records = [line.split() for line in packed.read_text(encoding="ascii").splitlines()]
    matches = [record for record in records if record[-1:] == [ref]]
    return matches == [[oid, ref]] and not lock.exists()


def install_reference_transaction_hook(repo_root: Path) -> Path:
    """Install a reference hook without replacing an existing owner chain.

    The shim resolves the policy script from the current worktree first and
    falls back to the primary checkout (the parent of the common git
    directory), because linked worktrees checked out at commits that predate
    this script would otherwise fail every reference update with a missing
    file instead of a policy verdict. If neither script exists, the shim
    refuses the transaction. An identical executable installation is a no-op.

    Parameters
    ----------
    repo_root
        Existing repository whose Git-configured hook directory is used.

    Returns
    -------
    Path
        Installed or already identical executable hook path.

    Raises
    ------
    FileExistsError
        If the target is an existing nonidentical hook, symlink, nonexecutable
        hook, or another process creates the target during installation.
        Review existing chains explicitly; no automatic migration is attempted.
    OSError
        If hook storage cannot be read or the complete executable cannot be
        published. The installer never falls back to overwriting a target.

    """
    # Resolve the directory only: resolving the leaf would follow an existing
    # hook symlink and potentially overwrite a different owner's script.
    hook_path = _git_path(repo_root, "hooks") / "reference-transaction"
    hook_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(
        (
            "#!/usr/bin/env sh",
            "# Installed by tools/enforce_main_branch_policy.py",
            'python_bin="${SCPN_QC_PYTHON:-python3}"',
            'repo_root="$(git rev-parse --show-toplevel)" || exit 1',
            'script="$repo_root/tools/enforce_main_branch_policy.py"',
            'if [ ! -f "$script" ]; then',
            '    common_dir="$(git rev-parse --path-format=absolute --git-common-dir)" || exit 1',
            '    script="$(dirname "$common_dir")/tools/enforce_main_branch_policy.py"',
            "fi",
            'if [ ! -f "$script" ]; then',
            '    echo "enforce_main_branch_policy.py not found; refusing transaction" >&2',
            "    exit 1",
            "fi",
            'exec "$python_bin" "$script" reference-transaction "$@"',
            "",
        )
    )
    if hook_path.is_symlink():
        raise FileExistsError(f"preserve existing hook symlink: {hook_path}")
    if hook_path.exists():
        if (
            hook_path.is_file()
            and hook_path.read_bytes() == content.encode("utf-8")
            and hook_path.stat().st_mode & stat.S_IXUSR
        ):
            return hook_path
        raise FileExistsError(f"preserve existing hook; review its chain: {hook_path}")
    # A same-directory hard link atomically publishes the complete executable
    # and fails if any competing installer created the target. Never replace.
    with tempfile.NamedTemporaryFile(dir=hook_path.parent, prefix=".reference-hook-") as staged:
        staged.write(content.encode("utf-8"))
        staged.flush()
        os.fchmod(staged.fileno(), 0o700)
        os.fsync(staged.fileno())
        os.link(staged.name, hook_path)
    return hook_path


def _fail_if_needed(findings: Sequence[BranchPolicyFinding]) -> int:
    """Print findings and return a hook-compatible exit code."""
    if not findings:
        return 0
    print(render_findings(findings), file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the branch-policy command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    reference_parser = subparsers.add_parser("reference-transaction")
    # Git emits hook states beyond the documented prepared/committed/aborted
    # triple (newer versions add e.g. "preparing"); only "prepared" carries a
    # policy decision, so unknown states must pass through instead of aborting
    # every reference update with an argparse error.
    reference_parser.add_argument("state")
    subparsers.add_parser("pre-push")
    subparsers.add_parser("install")
    args = parser.parse_args(argv)

    if args.command == "reference-transaction":
        return _fail_if_needed(
            evaluate_reference_transaction(
                sys.stdin, args.state, _current_ref_oid, _is_packed_ref_prune
            )
        )
    if args.command == "pre-push":
        return _fail_if_needed(evaluate_pre_push(sys.stdin))
    if args.command == "install":
        hook_path = install_reference_transaction_hook(_repo_root())
        print(f"installed {hook_path}")
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

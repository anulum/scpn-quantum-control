#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — Vault-Pattern Secret Scanner
"""Custom pre-commit secret scanner for vault-specific credential patterns.

Complements gitleaks (which catches generic high-entropy strings and
standardised token formats) by checking for distinctive substrings that
appear in the ANULUM credentials vault, and for `password: value` lines
whose value is too short or too regular for a generic pattern.

How it works:
  1. Reads the vault file at `ANULUM_VAULT_PATH`, or the generic
     per-user config fallback when the environment variable is unset.
  2. Extracts distinctive credential-shaped tokens from the vault via
     a conservative regex (16+ characters with letters and digits). The
     Markdown, quotes and `name:` around a value are not part of it.
  3. Filters out short common words and obvious non-secrets.
  4. Checks every line the staged changes add (`git diff --cached`)
     against the extracted list; any match is a fail. With a range of
     commits it checks what each commit adds and its message, because a
     value that a later commit removes is still published.

pre-commit names the range in its environment when it runs for one, as
before a push. The scan then reads that range: nothing is staged there.

This hook is OPTIONAL on machines without vault access — if the vault
is not found, the hook exits 0 with a warning. On the author's dev
machine where the vault exists, the hook is strict: when Git or a file
cannot be read, nothing was checked, and the hook fails.

Exit status: 0 no match, 1 at least one match, 2 the scan could not run.

Limit: files Git treats as binary are not read. gitleaks and review
cover them.

Usage (pre-commit):
  Add this as a local hook in .pre-commit-config.yaml:
    - id: check-secrets
      name: vault-pattern secret scan
      entry: python tools/check_secrets.py
      language: python
      pass_filenames: false

Manual run:
  python tools/check_secrets.py              # scan staged changes
  python tools/check_secrets.py --all        # scan entire working tree
  python tools/check_secrets.py --range origin/main..HEAD  # scan commits
  python tools/check_secrets.py --show-count # show pattern count only
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

DEFAULT_VAULT = Path(
    os.environ.get(
        "ANULUM_VAULT_PATH",
        "~/.config/scpn-quantum-control/credentials.md",
    )
).expanduser()

# One scanned line: where it stands ("path:line") and its text.
Line = tuple[str, str]


class ScanUnavailableError(RuntimeError):
    """The content to check could not be read, so no result may be reported."""


# Conservative extraction: match substrings that look like secrets.
# - 16+ non-whitespace characters (below this, too many false positives)
# - must contain mixed character classes (letter+digit or similar)
# - excludes obvious non-secrets (URLs, emails, file paths, markdown)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-\.,<>/=+!@#\$%\^&\*()\[\]{}|:;'\"~`]{16,}")

# Minimum token length to consider a credential candidate from the vault.
_MIN_TOKEN_LEN = 16

# Never match on common non-secret substrings (markdown, URLs, etc.).
_IGNORE_PATTERNS = [
    # Markdown / documentation
    r"^https?://",
    r"^www\.",
    r"^/media/",
    r"^/home/",
    r"^/tmp/",
    r"@anulum\.li$",  # email domain
    r"@gmail\.com$",  # email domain
    r"^scpn-",  # repo names
    r"^director-",  # repo names
    r"^sc-neurocore",
    r"^remanentia",
    r"^fluctara",
    r"^ANULUM",
    r"^----+",  # markdown rules
    r"^====+",
    r"^####+",
    r"^```",
    # Generic non-secret strings
    r"^(None|True|False|NULL|null|undefined)$",
    # Version strings
    r"^\d+\.\d+\.\d+",
    # File extensions / paths
    r"\.(py|rs|md|json|yaml|yml|toml|html|css|js|txt|log)$",
    # Common SCPN/physics terms that could look secret-ish
    r"^(SCPN|UPDE|K_nm|K_alpha|Kuramoto|Hamiltonian|Trotter|Lindblad)",
]
_IGNORE_RE = [re.compile(p) for p in _IGNORE_PATTERNS]

# Punctuation a vault puts around a value: Markdown, quotes, brackets, list separators.
_WRAPPING = "`\"'()[]{}<>*,;:|."


def _shannon_entropy(s: str) -> float:
    """Shannon entropy in bits per character."""
    from collections import Counter
    from math import log2

    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * log2(c / total) for c in counts.values())


def _is_ignorable(token: str) -> bool:
    """Return True if the token should NOT be treated as a secret.

    Conservative filter — prefer false negatives (missed leak) over
    false positives (noisy hook that users disable).
    """
    if len(token) < _MIN_TOKEN_LEN:
        return True
    for pattern in _IGNORE_RE:
        if pattern.search(token):
            return True
    # Exclude pure alphabetic words (English/Slovak text)
    if token.isalpha():
        return True
    # Exclude tokens that are all the same character
    if len(set(token)) < 4:
        return True
    # Require mixed character classes — a token must have at least one
    # digit and one letter to be considered credential-shaped.
    has_digit = any(c.isdigit() for c in token)
    has_alpha = any(c.isalpha() for c in token)
    if not (has_digit and has_alpha):
        return True
    # Shannon entropy threshold — real credentials have H > 3.5 bits/char
    # typically. Words and formatted strings sit around 2.5-3.0.
    return _shannon_entropy(token) < 3.5


def _credential_forms(entry: str) -> set[str]:
    """Return the credentials one run of vault characters holds, without their wrapping.

    A leak repeats the value, not the backticks, table bars or ``name:`` the vault writes
    around it. A form that contains another one is dropped: its lines match the shorter form.
    """
    forms: set[str] = set()
    for cell in entry.split("|"):
        bare = cell.strip(_WRAPPING)
        if any(pattern.search(bare) for pattern in _IGNORE_RE):
            continue
        forms |= {cell, bare, re.split("[:=]", bare, maxsplit=1)[-1].strip(_WRAPPING)}
    kept = {form for form in forms if not _is_ignorable(form)}
    return {form for form in kept if not any(other != form and other in form for other in kept)}


def extract_vault_tokens(vault_path: Path) -> set[str]:
    """Extract distinctive credential-shaped tokens from the vault."""
    try:
        text = vault_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeError) as error:
        raise ScanUnavailableError(f"the vault cannot be read: {type(error).__name__}") from error
    tokens: set[str] = set()
    for entry in _TOKEN_RE.findall(text):
        tokens |= _credential_forms(entry)
    return tokens


def _git(*arguments: str) -> bytes:
    """Return the output of one git command, or raise when git did not complete it."""
    located = shutil.which("git")
    if located is None:
        raise ScanUnavailableError("git is not on the search path")
    try:
        result = subprocess.run(
            [str(Path(located).resolve()), *arguments], capture_output=True, check=False
        )
    except OSError as error:
        raise ScanUnavailableError(f"git does not start: {type(error).__name__}") from error
    if result.returncode != 0:
        raise ScanUnavailableError(f"git ended with status {result.returncode}")
    return result.stdout


def added_lines(diff: str) -> list[Line]:
    """Return every line a unified diff adds.

    Parameters
    ----------
    diff : str
        Output of ``git diff`` with the prefixes ``a/`` and ``b/``.

    Returns
    -------
    list of tuple
        The place (``path:line`` in the new file) and the text of each added line. Only a
        header can name a file, so added text that looks like a header still counts as text.

    """
    lines: list[Line] = []
    path = ""
    number = 0
    header = True
    for line in diff.split("\n"):
        hunk = re.match(r"@@ -\S+ \+(\d+)", line)
        if line.startswith("diff --git "):
            header = True
        elif hunk:
            header = False
            number = int(hunk[1])
        elif header and line.startswith("+++ "):
            path = line.removeprefix("+++ ").removeprefix("b/").rstrip("\t")
        elif not header and line.startswith("+"):
            lines.append((f"{path}:{number}", line[1:]))
            number += 1
    return lines


# One form of the text whatever the user's diff settings are.
_PLAIN_DIFF = (
    "--unified=0",
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)


def staged_lines() -> list[Line]:
    """Return the lines the staged changes add."""
    diff = _git("-c", "core.quotePath=false", "diff", "--cached", *_PLAIN_DIFF)
    return added_lines(diff.decode("utf-8", errors="replace"))


def commit_lines(revisions: str) -> Iterator[Line]:
    """Yield the message and the added lines of every commit in a range.

    Parameters
    ----------
    revisions : str
        Range as Git reads it, for example ``origin/main..HEAD``.

    Yields
    ------
    tuple
        The place (``commit message:line`` or ``commit path:line``) and the text of a line. A
        merge is compared with each of its parents.

    Raises
    ------
    ScanUnavailableError
        Git cannot read the range, or it holds no commit, so nothing would be checked.

    """
    commits = _git("rev-list", "--reverse", "--end-of-options", revisions, "--").split()
    if not commits:
        raise ScanUnavailableError(f"no commit in the range {revisions}")
    for commit in (raw.decode("ascii") for raw in commits):
        message = _git("show", "--no-patch", "--format=%B", commit).decode(
            "utf-8", errors="replace"
        )
        for number, line in enumerate(message.split("\n"), start=1):
            yield f"{commit[:12]} message:{number}", line
        diff = _git(
            "-c", "core.quotePath=false", "diff-tree", "-p", "-m", "--root", *_PLAIN_DIFF, commit
        )
        for where, line in added_lines(diff.decode("utf-8", errors="replace")):
            yield f"{commit[:12]} {where}", line


# Tracked formats that hold no text to scan.
_BINARY_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bin",
        ".so",
        ".pyc",
        ".wheel",
        ".whl",
    }
)


def working_tree_lines(tokens: Iterable[str]) -> Iterator[Line]:
    """Yield the lines of the tracked text files that can hold a match, from any folder.

    A file without any of the tokens and any credential keyword is left out as a whole.
    """
    root = Path(os.fsdecode(_git("rev-parse", "--show-toplevel").removesuffix(b"\n")))
    for raw in _git("-C", str(root), "ls-files", "-z").split(b"\0"):
        name = os.fsdecode(raw)
        path = root / name
        # A deleted file, a submodule and a link to nowhere have no content here.
        if not path.is_file() or path.suffix in _BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            raise ScanUnavailableError(f"{name} cannot be read: {type(error).__name__}") from error
        if _names_a_credential(text) or scan_for_tokens(text, tokens):
            for number, line in enumerate(text.split("\n"), start=1):
                yield f"{name}:{number}", line


def scan_for_tokens(line: str, tokens: Iterable[str]) -> list[str]:
    """Return the vault tokens that occur in ``line``."""
    return [token for token in tokens if token in line]


# Keyword-based detection: catch a short literal after `password:` and similar names
# even when the value is below the entropy threshold.
_KEYWORD_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token|access[_-]?key)\b"
    r"\s*[:=]\s*"
    r"(?P<quote>[\"'`]?)"
    r"(?P<value>[^\s\"'`]{6,})"
    r"[\"'`]?"
)
# Every keyword above holds one of these, so text without them needs no pattern search.
_KEYWORD_STEMS = ("passw", "pwd", "secret", "api", "token", "access")

# Accept these placeholder values silently (they are not real secrets).
_PLACEHOLDER_VALUES = {
    "none",
    "null",
    "xxx",
    "xxxxx",
    "<password>",
    "<redacted>",
    "redacted",
    "placeholder",
    "your-password-here",
    "your_password_here",
    "yourpassword",
    "changeme",
    "example",
    "dummy",
    "fake",
    "mock",
    "todo",
    "tbd",
    "${ftp_pass}",
    "$ftp_pass",
    "$(ftp_pass)",
    "env.ftp_pass",
    "os.environ",
}

# Substring patterns that indicate a placeholder / test fixture value.
# If the value contains any of these, it is almost certainly not a real
# credential and we skip it silently.
_PLACEHOLDER_SUBSTRINGS = (
    "fake_",
    "mock_",
    "dummy_",
    "test_token",
    "test_key",
    "test-token",
    "test-key",
    "example_",
    "placeholder_",
    "your_",
    "YOUR_",
    "<",
    ">",  # angle-bracket placeholders like <FTP_PASS>
    "${",
    "}",  # shell-variable substitution
    "..",  # truncation marker
    "***",
)


def _names_a_credential(text: str) -> bool:
    """Return whether ``text`` holds a part of a credential keyword in any letter case."""
    lowered = text.lower()
    return any(stem in lowered for stem in _KEYWORD_STEMS)


def scan_keyword_passwords(line: str) -> list[tuple[str, str]]:
    """Return each ``password: VALUE`` in ``line`` whose VALUE is not a placeholder.

    Returns the keyword and the value.
    """
    hits: list[tuple[str, str]] = []
    if not _names_a_credential(line):
        return hits
    for match in _KEYWORD_RE.finditer(line):
        value = match.group("value").strip("`'\";,.")
        keyword = match.group(1)
        value_lower = value.lower()
        if value_lower in _PLACEHOLDER_VALUES:
            continue
        if any(sub in value for sub in _PLACEHOLDER_SUBSTRINGS):
            continue
        # Skip obvious env var / shell variable references
        if value.startswith(("$", "${", "%{", "os.environ", "env[", "env.")):
            continue
        # Skip function calls / path lookups (contain parens/brackets)
        if "(" in value or "[" in value:
            continue
        # Skip code-pattern values that are clearly variable references
        # (Python attribute access: args.token, self.token, kwargs.token,
        #  api_key (a variable), request.token, cfg.token, etc.)
        if "." in value and not value.startswith("/"):
            # Treat "foo.bar" as a variable reference unless it looks
            # like a file extension (e.g. "abc.pem" is suspicious)
            head, _, tail = value.partition(".")
            if head.isidentifier() and tail.replace("_", "").replace(".", "").isalnum():
                continue
        # Skip Python keyword arguments where value is an identifier
        # (e.g. `token=api_key`, `password=pwd`). In quotes it is a literal, and with a
        # digit in it a likely password.
        if value.isidentifier() and not (match.group("quote") and re.search(r"\d", value)):
            continue
        hits.append((keyword, value))
    return hits


def redact(token: str) -> str:
    """Redact a token for safe display (show first 3 chars + length)."""
    if len(token) <= 4:
        return f"<{len(token)}ch>"
    return f"{token[:3]}***<{len(token)}ch>"


def _report(found: list[tuple[str, str]], kind: str, scope: str) -> None:
    """Print the redacted matches of one kind, each value once with the places it stands in."""
    print(f"[check-secrets] FAIL — {len(found)} {kind} match(es) in {scope}:")
    places: dict[str, list[str]] = {}
    for shown, where in found:
        places.setdefault(shown, []).append(where)
    for shown, where_all in sorted(places.items()):
        more = f" and {len(where_all) - 3} more" if len(where_all) > 3 else ""
        print(f"  - {shown}  ({', '.join(where_all[:3])}{more})")


def _scan(lines: Iterable[Line], tokens: set[str], scope: str) -> int:
    """Check every line, print what was found and return the exit status."""
    vault_hits: list[tuple[str, str]] = []
    keyword_hits: list[tuple[str, str]] = []
    for where, text in lines:
        vault_hits += [(redact(token), where) for token in scan_for_tokens(text, tokens)]
        keyword_hits += [
            (f"{keyword} = {redact(value)}", where)
            for keyword, value in scan_keyword_passwords(text)
        ]
    if vault_hits:
        _report(vault_hits, "vault token", scope)
    if keyword_hits:
        _report(keyword_hits, "keyword-password", scope)
    if not vault_hits and not keyword_hits:
        return 0
    print(
        "\n[check-secrets] Remove the credentials (and any derived strings) "
        "before committing.\n"
        "[check-secrets] Use environment variables or read from the vault "
        "at runtime instead."
    )
    return 1


def _range_of_pre_commit() -> str | None:
    """Return the range pre-commit runs for, or nothing when it runs for staged changes."""
    base, head = os.environ.get("PRE_COMMIT_FROM_REF"), os.environ.get("PRE_COMMIT_TO_REF")
    return f"{base}..{head}" if base and head else None


def main(argv: Sequence[str] | None = None) -> int:
    """Run the vault-pattern scanner against the repository tree.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments without the program name; the process arguments unless given.

    Returns
    -------
    int
        0 without a match, 1 with at least one, 2 when the scan could not run.

    """
    parser = argparse.ArgumentParser(description="Vault-pattern secret scanner")
    parser.add_argument(
        "--vault",
        default=str(DEFAULT_VAULT),
        help=f"Path to the credentials vault (default: {DEFAULT_VAULT})",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--all",
        action="store_true",
        help="Scan the entire working tree, not just staged changes",
    )
    scope.add_argument(
        "--range",
        default=_range_of_pre_commit(),
        help="Scan the messages and added lines of these commits, for example origin/main..HEAD",
    )
    parser.add_argument(
        "--show-count",
        action="store_true",
        help="Only print how many patterns were extracted from the vault",
    )
    args = parser.parse_args(argv)
    vault_path = Path(args.vault)
    try:
        tokens = extract_vault_tokens(vault_path)
        if not tokens:
            print(
                f"[check-secrets] vault not found or empty: {vault_path}\n"
                "[check-secrets] skipping vault-pattern scan (generic scan still "
                "handled by gitleaks). Set ANULUM_VAULT_PATH to enable.",
                file=sys.stderr,
            )
            return 0
        if args.show_count:
            print(f"[check-secrets] extracted {len(tokens)} candidate tokens from vault")
            return 0
        if args.all:
            return _scan(working_tree_lines(tokens), tokens, "working tree")
        if args.range is not None:
            return _scan(commit_lines(args.range), tokens, f"commits {args.range}")
        return _scan(staged_lines(), tokens, "staged changes")
    except ScanUnavailableError as error:
        print(f"[check-secrets] ERROR — nothing was checked: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

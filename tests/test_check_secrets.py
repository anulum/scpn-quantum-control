# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for vault-pattern secret scanner
"""The vault-pattern secret scanner, run as its hook runs it on real Git repositories."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest
from _script_process import REPOSITORY, run_script

from tools.check_secrets import main

SCRIPT = REPOSITORY / "tools" / "check_secrets.py"
CANDIDATE = "CredentialCandidate123!"
# The words are joined here so that this file holds no line the scanner itself reports.
PASSWORD = "pass" + "word"
SECRET = "se" + "cret"


def _environment(**changes: str) -> dict[str, str]:
    """Return this process's environment without the repository a running Git hook names."""
    kept = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    kept.pop("ANULUM_VAULT_PATH", None)
    return kept | changes


def _git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", *arguments], cwd=repository, env=_environment(), check=True, capture_output=True
    )


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Return a new Git repository with one committed file."""
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "--quiet")
    _git(root, "config", "user.name", "Test Author")
    _git(root, "config", "user.email", "author@example.invalid")
    (root / "kept.txt").write_text(f"old value {CANDIDATE}\nsafe\n", encoding="utf-8")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--message", "first")
    return root


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    """Return a vault that holds one credential."""
    path = tmp_path / "CREDENTIALS.md"
    path.write_text(f"api credential: {CANDIDATE}\n", encoding="utf-8")
    return path


def _stage(repository: Path, name: str, text: str) -> None:
    (repository / name).write_text(text, encoding="utf-8")
    _git(repository, "add", "--all")


def _scan(
    folder: Path, vault: Path, *options: str, environment: Mapping[str, str] | None = None
) -> tuple[int, str, str]:
    env = _environment() if environment is None else environment
    done = run_script(SCRIPT, "--vault", vault, *options, cwd=folder, env=env)
    assert CANDIDATE not in done.stdout + done.stderr
    return done.returncode, done.stdout, done.stderr


@pytest.mark.parametrize(
    "written",
    [
        "{}",
        "`{}`",
        '"{}"',
        "'{}'",
        "**{}**",
        "({})",
        "<{}>",
        "{},",
        "|{}|",
        "| service | `{}` |",
        "service|{}|owner",
        "key:{}",
        "KEY={}",
        "`login:{}`",
    ],
)
def test_a_staged_credential_is_found_however_the_vault_writes_it(
    repository: Path, tmp_path: Path, written: str
) -> None:
    """A leak repeats the value alone, without what the vault puts around it."""
    vault = tmp_path / "CREDENTIALS.md"
    vault.write_text(f"entry {written.format(CANDIDATE)} end\n", encoding="utf-8")
    _stage(repository, "settings.py", f"value = '{CANDIDATE}'\n")

    status, output, _ = _scan(repository, vault)

    assert status == 1
    assert "1 vault token match(es) in staged changes" in output
    assert "keyword-password" not in output
    assert "Cre***<" in output and "(settings.py:1)" in output


@pytest.mark.parametrize(
    "entry",
    [
        "https://github.com/anulum/scpn-quantum-control2",
        "(https://example.test/page123XYZabc)",
        "`scpn-quantum-control-2026`",
        "plainalphabeticcredential",
        "short1",
        "aaa111aaa111aaa1",
        "!!!!@@@@####$$$$",
        "aaaabbbbcccc1111",
        "1.4.1-rc1+build.20261222",
    ],
)
def test_a_vault_entry_that_is_no_credential_matches_nothing(
    repository: Path, tmp_path: Path, entry: str
) -> None:
    """Links, names, words and regular strings of a vault may appear in the repository."""
    vault = tmp_path / "CREDENTIALS.md"
    vault.write_text(f"{entry}\n{CANDIDATE}\n", encoding="utf-8")
    _stage(repository, "notes.txt", f"see {entry}\n")

    assert _scan(repository, vault) == (0, "", "")
    assert _scan(repository, vault, "--show-count")[1].count("extracted 1 candidate") == 1


def test_the_value_of_a_named_entry_may_be_no_credential_itself(
    repository: Path, tmp_path: Path
) -> None:
    """A vault that names a public repository does not make that name a credential."""
    vault = tmp_path / "CREDENTIALS.md"
    vault.write_text("repository:scpn-quantum-control-2026\n", encoding="utf-8")
    _stage(repository, "notes.txt", "see scpn-quantum-control-2026\n")

    assert _scan(repository, vault) == (0, "", "")


def test_a_value_too_short_without_its_wrapping_is_matched_with_it(
    repository: Path, tmp_path: Path
) -> None:
    """Sixteen characters are the least a credential needs; its brackets may complete them."""
    vault = tmp_path / "CREDENTIALS.md"
    vault.write_text("(Abcdef123456789)\n", encoding="utf-8")
    _stage(repository, "bare.txt", "Abcdef123456789\n")
    assert _scan(repository, vault)[0] == 0

    _stage(repository, "wrapped.txt", "(Abcdef123456789)\n")
    status, output, _ = _scan(repository, vault)
    assert status == 1 and "(wrapped.txt:1)" in output


def test_only_added_text_counts_and_every_added_line_does(repository: Path, vault: Path) -> None:
    """A removed line is no leak; added text is one even where it looks like a diff header."""
    _stage(repository, "kept.txt", "safe\n")
    assert _scan(repository, vault) == (0, "", "")

    _stage(repository, "patch.txt", f"first\n++ b/{CANDIDATE}\nsafe\x0c{CANDIDATE}\n")
    status, output, _ = _scan(repository, vault)
    assert status == 1
    assert "2 vault token match(es)" in output
    assert "(patch.txt:2, patch.txt:3)" in output


def test_a_change_inside_a_file_is_reported_at_its_own_line(repository: Path, vault: Path) -> None:
    """The place is the line of the new file, for each of several files."""
    lines = [f"line {number}" for number in range(40)]
    _stage(repository, "long.txt", "\n".join(lines))
    _git(repository, "commit", "--quiet", "--message", "long")
    lines[29] = CANDIDATE
    _stage(repository, "long.txt", "\n".join(lines))
    _stage(repository, "súbor s medzerou.txt", f"\n{CANDIDATE}\n")

    status, output, _ = _scan(repository, vault)

    assert status == 1
    assert "(long.txt:30, súbor s medzerou.txt:2)" in output


@pytest.mark.parametrize(
    "setting",
    [
        ("color.diff", "always"),
        ("diff.external", "true"),
        ("diff.noprefix", "true"),
        ("diff.mnemonicPrefix", "true"),
        ("core.quotePath", "true"),
    ],
)
def test_the_diff_settings_of_the_user_hide_nothing(
    repository: Path, vault: Path, setting: tuple[str, str]
) -> None:
    """The scanner reads the same diff whatever Git shows its user."""
    _git(repository, "config", *setting)
    _stage(repository, "kľúč.txt", f"{CANDIDATE}\n")

    status, output, _ = _scan(repository, vault)

    assert status == 1 and "(kľúč.txt:1)" in output


def test_a_git_that_cannot_answer_fails_the_check(
    repository: Path, vault: Path, tmp_path: Path
) -> None:
    """No Git, a Git that does not start and a repository it cannot read report no success."""
    _stage(repository, "settings.py", f"{CANDIDATE}\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "git").write_text(f"#!{tmp_path}/no-interpreter\n", encoding="utf-8")
    (broken / "git").chmod(0o755)

    for folder, search_path, reason in (
        (repository, empty, "git is not on the search path"),
        (repository, broken, "git does not start"),
        (tmp_path, None, "git ended with status"),
    ):
        environment = _environment(GIT_CEILING_DIRECTORIES=str(tmp_path.parent))
        if search_path is not None:
            environment["PATH"] = str(search_path)
        for options in ((), ("--all",)):
            status, output, error = _scan(folder, vault, *options, environment=environment)
            assert (status, output) == (2, ""), (reason, options)
            assert f"nothing was checked: {reason}" in error

    (repository / ".git" / "index").write_bytes(b"not an index")
    for options in ((), ("--all",)):
        status, output, error = _scan(repository, vault, *options)
        assert (status, output) == (2, "")
        assert "nothing was checked: git ended with status 128" in error


def test_the_whole_tree_is_read_from_any_folder(repository: Path, vault: Path) -> None:
    """Every tracked text file counts, whatever its name and wherever the scan starts."""
    inner = repository / "inner"
    inner.mkdir()
    (inner / "deep.txt").write_text(f"{CANDIDATE}\n", encoding="utf-8")
    (repository / "kľúč.txt").write_text(f"\n\n{CANDIDATE}\n", encoding="utf-8")
    (repository / "nowhere").symlink_to("missing")
    (repository / "image.png").write_text(CANDIDATE, encoding="utf-8")
    (repository / "plain.txt").write_text("nothing to see\n", encoding="utf-8")
    (repository / "deleted.txt").write_text(CANDIDATE, encoding="utf-8")
    _git(repository, "add", "--all")
    (repository / "deleted.txt").unlink()
    (repository / "untracked.txt").write_text(CANDIDATE, encoding="utf-8")

    for folder in (repository, inner):
        status, output, _ = _scan(folder, vault, "--all")
        assert status == 1
        assert "3 vault token match(es) in working tree" in output
        assert "(inner/deep.txt:1, kept.txt:1, kľúč.txt:3)" in output


def test_a_tracked_file_that_cannot_be_read_fails_the_check(repository: Path, vault: Path) -> None:
    """A file the scanner cannot read may hold anything, so the check does not pass."""
    # The kernel lets nobody, not even the superuser, read this process memory from its start.
    (repository / "memory").symlink_to("/proc/self/mem")
    _git(repository, "add", "--all")

    status, _, error = _scan(repository, vault, "--all")

    assert status == 2
    assert "nothing was checked: memory cannot be read: OSError" in error


@pytest.mark.parametrize(
    ("line", "shown"),
    [
        (f"{SECRET} = literal-value", f"{SECRET} = lit***<13ch>"),
        (f"// {SECRET}: literal-value", f"{SECRET} = lit***<13ch>"),
        (f"{SECRET.upper()} = literal-value", f"{SECRET.upper()} = lit***<13ch>"),
        (f"{SECRET} = 123.abc", f"{SECRET} = 123***<7ch>"),
        (f"{PASSWORD}: xyz-123", f"{PASSWORD} = xyz***<7ch>"),
        (f'{PASSWORD} = "hunter2abc"', f"{PASSWORD} = hun***<10ch>"),
        (f"{PASSWORD} = ;;ab-c;;", f"{PASSWORD} = <4ch>"),
    ],
)
def test_a_literal_password_is_reported_without_a_vault_entry(
    repository: Path, vault: Path, line: str, shown: str
) -> None:
    """A keyword followed by a literal value is a leak however short the value is."""
    _stage(repository, "settings.txt", f"{line}\n")

    status, output, _ = _scan(repository, vault)

    assert status == 1
    assert "1 keyword-password match(es) in staged changes" in output
    assert "vault token" not in output
    assert f"  - {shown}  (settings.txt:1)\n" in output


@pytest.mark.parametrize(
    "line",
    [
        f"{PASSWORD} = '<password>'",
        f"{PASSWORD} = 'changeme'",
        "api_key = os.environ['API_KEY']",
        "api_key = build_key()",
        "api_key = settings['KEY-1']",
        "token = fake_token-for-tests",
        "token = args.token",
        "access_key = cfg.access_key",
        "passwd = $FTP_PASS",
        f"{PASSWORD} = {PASSWORD}_value",
        "token: float64",
        f'{SECRET} = "pending"',
    ],
)
def test_a_placeholder_or_a_reference_is_no_password(
    repository: Path, vault: Path, line: str
) -> None:
    """Placeholders, variables, calls and types name a credential without holding one."""
    _stage(repository, "settings.txt", f"{line}\n")

    assert _scan(repository, vault) == (0, "", "")


def test_a_repeated_leak_is_listed_once_with_its_first_places(
    repository: Path, vault: Path
) -> None:
    """Both kinds of match appear in one report that names the remedy."""
    _stage(repository, "many.txt", f"{CANDIDATE}\n" * 5 + f"{SECRET} = literal-value\n" * 3)

    status, output, _ = _scan(repository, vault)

    assert status == 1
    assert "5 vault token match(es)" in output and "3 keyword-password match(es)" in output
    assert output.count("  - ") == 2
    assert "(many.txt:1, many.txt:2, many.txt:3 and 2 more)" in output
    assert "(many.txt:6, many.txt:7, many.txt:8)" in output
    assert "Remove the credentials" in output


def test_the_scan_is_skipped_only_without_a_vault(repository: Path, tmp_path: Path) -> None:
    """A machine without a vault passes with a warning; a vault nobody can read does not."""
    _stage(repository, "settings.py", f"{CANDIDATE}\n")
    status, output, error = _scan(repository, tmp_path / "missing.md")
    assert (status, output) == (0, "")
    assert "vault not found or empty" in error

    (tmp_path / "folder.md").mkdir()
    (tmp_path / "latin.md").write_bytes(b"\xe9\xff\xfe")
    for name, reason in (("folder.md", "IsADirectoryError"), ("latin.md", "UnicodeDecodeError")):
        status, output, error = _scan(repository, tmp_path / name)
        assert (status, output) == (2, "")
        assert f"nothing was checked: the vault cannot be read: {reason}" in error


def test_the_default_vault_is_the_named_one_or_the_one_in_the_home_folder(
    repository: Path, vault: Path, tmp_path: Path
) -> None:
    """Without options the hook finds the vault of the user who runs it."""
    _stage(repository, "settings.py", f"{CANDIDATE}\n")
    home = tmp_path / "home"
    folder = home / ".config" / "scpn-quantum-control"
    folder.mkdir(parents=True)

    def status(**changes: str) -> int:
        env = _environment(HOME=str(home), **changes)
        return run_script(SCRIPT, cwd=repository, env=env).returncode

    assert status() == 0
    assert status(ANULUM_VAULT_PATH=str(vault)) == 1
    (folder / "credentials.md").write_bytes(vault.read_bytes())
    assert status() == 1


def test_the_command_also_takes_its_arguments_from_a_caller(
    vault: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Another tool can call the command with its own arguments."""
    assert main(["--vault", str(vault), "--show-count"]) == 0
    assert capsys.readouterr().out == ("[check-secrets] extracted 1 candidate tokens from vault\n")

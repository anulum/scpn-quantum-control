# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — DOI record checker
"""Verify the DOI links of the Markdown files at the registries that hold their records.

A publisher's page can be away or refuse a program while the DOI stays valid, so
the link check does not open those pages. The record itself answers whether an
identifier exists: DataCite for Zenodo, where it also has to be findable, and the
handle registry of ``doi.org`` for every other agency.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

DATACITE_HOST = "api.datacite.org"
"""Host that holds the records of Zenodo."""
HANDLE_HOST = "doi.org"
"""Host whose registry knows the identifiers of every DOI agency."""
ZENODO_DOI_RE = re.compile(
    r"https://(?:doi\.org/|zenodo\.org/(?:badge/DOI/|doi/))"
    r"(10\.5281/zenodo\.\d+)(?:\.svg)?",
    re.IGNORECASE,
)
OTHER_DOI_RE = re.compile(
    r"https://(?:dx\.)?doi\.org/(?!10\.5281/zenodo\.)(10\.\d{4,9}/[^\s<>\"'`\]]+)", re.IGNORECASE
)
SKIPPED_DIRECTORIES = frozenset({".git", ".coordination", "paper", "site"})


def _without_markup(link: str) -> str:
    """Cut the text of a link where a bracket of the surrounding Markdown closes."""
    depth = 0
    for index, character in enumerate(link):
        depth += {"(": 1, ")": -1}.get(character, 0)
        if depth < 0:
            link = link[:index]
            break
    return link.rstrip(".,;:*")


def extract_zenodo_dois(text: str) -> set[str]:
    """Return normalised Zenodo DOI identifiers referenced by URL in text."""
    return {match.group(1).lower() for match in ZENODO_DOI_RE.finditer(text)}


def extract_other_dois(text: str) -> set[str]:
    """Return normalised DOI identifiers of all other agencies linked in text."""
    return {_without_markup(match.group(1)).lower() for match in OTHER_DOI_RE.finditer(text)}


def collect_dois(root: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Collect the unique identifiers of the link-checked Markdown files.

    Parameters
    ----------
    root : pathlib.Path
        Folder whose Markdown files are read.

    Returns
    -------
    tuple of tuple of str
        The identifiers of Zenodo and those of all other agencies, both sorted.

    """
    zenodo: set[str] = set()
    others: set[str] = set()
    for path in root.rglob("*.md"):
        folders = path.relative_to(root).parts[:-1]
        if any(part in SKIPPED_DIRECTORIES or part.startswith(".venv") for part in folders):
            continue
        text = path.read_text(encoding="utf-8")
        zenodo |= extract_zenodo_dois(text)
        others |= extract_other_dois(text)
    return tuple(sorted(zenodo)), tuple(sorted(others))


def _fetch_record(host: str, path: str, *, timeout: float, retries: int) -> Mapping[str, Any]:
    """Return the JSON object of a registry; 404 with one is an answer, anything else is repeated."""
    headers = {"Accept": "application/json", "User-Agent": "scpn-link-check/1"}
    last_error: Exception | None = None
    for attempt in range(retries):
        connection = http.client.HTTPSConnection(host, timeout=timeout)
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            body = response.read()
            if response.status not in (200, 404):
                raise ValueError(f"{host} answered HTTP {response.status}")
            payload = json.loads(body)
            if not isinstance(payload, Mapping):
                raise ValueError(f"{host} did not answer with a JSON object")
            return payload
        except (OSError, http.client.HTTPException, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 5))
        finally:
            connection.close()
    raise RuntimeError(f"request failed after {retries} attempt(s): {last_error}")


def validate_datacite_record(doi: str, payload: Mapping[str, Any]) -> None:
    """Require the requested DOI to be active and publicly findable."""
    data = payload.get("data")
    attributes = data.get("attributes") if isinstance(data, Mapping) else None
    if not isinstance(attributes, Mapping):
        raise ValueError("DataCite has no record with attributes")

    registered_doi = str(attributes.get("doi", "")).lower()
    if registered_doi != doi.lower():
        raise ValueError(f"DataCite returned DOI {registered_doi!r}")
    if attributes.get("isActive") is not True:
        raise ValueError("DOI is not active")
    if attributes.get("state") != "findable":
        raise ValueError(f"DOI state is {attributes.get('state')!r}, not 'findable'")


def validate_handle_record(doi: str, payload: Mapping[str, Any]) -> None:
    """Require the requested DOI to be registered with an address on the web."""
    if payload.get("responseCode") != 1:
        raise ValueError(f"DOI is not registered (response {payload.get('responseCode')!r})")
    if str(payload.get("handle", "")).lower() != doi.lower():
        raise ValueError(f"the registry returned DOI {payload.get('handle')!r}")
    values = payload.get("values")
    entries = [v for v in values if isinstance(v, Mapping)] if isinstance(values, list) else []
    addresses = [v["data"].get("value") for v in entries if isinstance(v.get("data"), Mapping)]
    if not any(str(address).startswith(("https://", "http://")) for address in addresses):
        raise ValueError("DOI has no address on the web")


def check_dois(
    root: Path,
    *,
    timeout: float = 20,
    retries: int = 3,
    datacite: str = DATACITE_HOST,
    handles: str = HANDLE_HOST,
) -> list[str]:
    """Check the record of every linked DOI.

    Parameters
    ----------
    root : pathlib.Path
        Folder whose Markdown files are read.
    timeout : float, optional
        Seconds that one request may take.
    retries : int, optional
        Number of attempts for a request without an answer.
    datacite, handles : str, optional
        Host, with a port if needed, that answers for Zenodo and for the others.

    Returns
    -------
    list of str
        One line for each identifier without a usable record.

    """
    failures: list[str] = []
    zenodo, others = collect_dois(root)
    questions = [(doi, datacite, "/dois/{}", validate_datacite_record) for doi in zenodo]
    questions += [
        (doi, handles, "/api/handles/{}?type=URL", validate_handle_record) for doi in others
    ]
    for doi, host, path, validate in questions:
        try:
            address = path.format(quote(doi, safe="/"))
            validate(doi, _fetch_record(host, address, timeout=timeout, retries=retries))
        except (RuntimeError, ValueError) as exc:
            failures.append(f"{doi}: {exc}")
        else:
            print(f"[ok] {doi}")
    print(f"Checked {len(zenodo)} Zenodo and {len(others)} other unique DOI record(s).")
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--datacite", default=DATACITE_HOST, help="host that answers for Zenodo")
    parser.add_argument("--handles", default=HANDLE_HOST, help="host that answers for the others")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.retries < 1:
        parser.error("--retries must be at least 1")

    failures = check_dois(
        args.root,
        timeout=args.timeout,
        retries=args.retries,
        datacite=args.datacite,
        handles=args.handles,
    )
    for failure in failures:
        print(f"[error] {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# scpn-quantum-control — DOI record checker tests
"""Tests for the check of DOI links, with a registry on this machine that speaks real HTTPS."""

from __future__ import annotations

import json
import os
import ssl
import subprocess
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from _script_process import REPOSITORY, run_script
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from tools.check_doi_records import (
    collect_dois,
    extract_other_dois,
    extract_zenodo_dois,
    validate_datacite_record,
    validate_handle_record,
)

TOOL = REPOSITORY / "tools" / "check_doi_records.py"
ZENODO = "10.5281/zenodo.20382000"
PAPER = "10.1038/s41586-019-0980-2"


def _datacite(
    doi: str = ZENODO, *, active: bool = True, state: str = "findable"
) -> dict[str, Any]:
    """Return a record as DataCite answers it."""
    return {"data": {"attributes": {"doi": doi, "isActive": active, "state": state}}}


def _handle(doi: str = PAPER, address: str = "https://example.org/paper") -> dict[str, Any]:
    """Return a record as the handle registry answers it."""
    return {"responseCode": 1, "handle": doi, "values": [{"data": {"value": address}}]}


class Registry:
    """HTTPS server on this machine that gives the answers of a test in their order."""

    def __init__(self, folder: Path) -> None:
        """Create a certificate for ``localhost`` and start to serve."""
        self.certificate = folder / "registry.pem"
        self.answers: dict[str, list[tuple[int, bytes]]] = {}
        self.requests: list[tuple[str, str | None]] = []
        registry = self

        class Handler(BaseHTTPRequestHandler):
            """Answer a request with the next prepared answer of its path."""

            def do_GET(self) -> None:
                """Note the request and send its answer; the last answer repeats."""
                registry.requests.append((self.path, self.headers["Accept"]))
                waiting = registry.answers[self.path]
                status, body = waiting.pop(0) if len(waiting) > 1 else waiting[0]
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        key_file = folder / "registry.key"
        self._certify(key_file)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(self.certificate, key_file)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.host = f"localhost:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _certify(self, key_file: Path) -> None:
        """Write a key and a certificate that names ``localhost`` and is its own authority."""
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
        now = datetime.now(UTC)
        certificate = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), True)
            .sign(key, hashes.SHA256())
        )
        self.certificate.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        key_file.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )

    def answer(self, path: str, *answers: tuple[int, object]) -> None:
        """Prepare the answers of one path; bytes are sent as they are, anything else as JSON."""
        self.answers[path] = [
            (status, body if isinstance(body, bytes) else json.dumps(body).encode())
            for status, body in answers
        ]

    def check(self, root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run the checker as a process that trusts this server and asks nobody else."""
        return run_script(
            TOOL,
            root,
            *("--datacite", self.host, "--handles", self.host, *arguments),
            env={**os.environ, "SSL_CERT_FILE": str(self.certificate)},
        )


@pytest.fixture
def registry(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Registry]:
    """Serve prepared records on this machine for one test."""
    running = Registry(tmp_path_factory.mktemp("registry"))
    yield running
    running.server.shutdown()
    running.server.server_close()


@pytest.fixture
def documents(tmp_path: Path) -> Path:
    """Return a folder with one link to Zenodo and one to a paper."""
    (tmp_path / "README.md").write_text(
        f"[data](https://doi.org/{ZENODO}) and [paper](https://doi.org/{PAPER}).", encoding="utf-8"
    )
    return tmp_path


def test_zenodo_addresses_of_every_form_give_the_same_identifier() -> None:
    """Supported Zenodo URLs are normalised to DOIs, others are left out."""
    text = """
    https://doi.org/10.5281/zenodo.20382000
    https://zenodo.org/doi/10.5281/ZENODO.20382000
    https://zenodo.org/badge/DOI/10.5281/zenodo.18821929.svg
    https://doi.org/10.1000/not-zenodo
    """
    assert extract_zenodo_dois(text) == {"10.5281/zenodo.18821929", "10.5281/zenodo.20382000"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[A](https://doi.org/10.1103/PhysRevA.89.042314).", "10.1103/physreva.89.042314"),
        ("([A](https://doi.org/10.1214/ss/1009213286)).", "10.1214/ss/1009213286"),
        ("[A](https://doi.org/10.1016/0370-2693(85)90374-9)", "10.1016/0370-2693(85)90374-9"),
        ("<https://dx.doi.org/10.1063/1.3002335>", "10.1063/1.3002335"),
        ("see https://doi.org/10.1177/0956797611417632.", "10.1177/0956797611417632"),
    ],
)
def test_other_identifiers_are_read_without_the_markup_around_them(
    text: str, expected: str
) -> None:
    """Brackets and full stops of the text do not belong to the identifier, its own brackets do."""
    assert extract_other_dois(text) == {expected}


def test_a_link_to_zenodo_is_not_counted_as_another_agency() -> None:
    """Each identifier is asked at one registry only."""
    assert extract_other_dois(f"https://doi.org/{ZENODO}") == set()


def test_folders_outside_the_link_check_are_skipped(documents: Path) -> None:
    """The identifiers come from the files that the link check reads."""
    for directory in ("paper", "site", ".coordination", ".venv-linux"):
        (documents / directory).mkdir()
        (documents / directory / "ignored.md").write_text(
            "https://doi.org/10.5281/zenodo.99999999 https://doi.org/10.1000/ignored",
            encoding="utf-8",
        )
    assert collect_dois(documents) == ((ZENODO,), (PAPER,))


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"errors": [{"status": "404"}]}, "no record"),
        (_datacite("10.5281/zenodo.2"), "returned DOI"),
        (_datacite(active=False), "not active"),
        (_datacite(state="registered"), "not 'findable'"),
    ],
)
def test_an_unusable_datacite_record_is_refused(payload: dict[str, Any], message: str) -> None:
    """The reason names what is missing in the record of Zenodo."""
    with pytest.raises(ValueError, match=message):
        validate_datacite_record(ZENODO, payload)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"responseCode": 100, "handle": PAPER}, "not registered \\(response 100\\)"),
        (_handle("10.1038/another"), "returned DOI '10.1038/another'"),
        (_handle(address="mailto:somebody"), "no address on the web"),
        ({"responseCode": 1, "handle": PAPER, "values": "text"}, "no address on the web"),
        ({"responseCode": 1, "handle": PAPER, "values": [1, {"data": 2}]}, "no address"),
    ],
)
def test_an_unusable_handle_record_is_refused(payload: dict[str, Any], message: str) -> None:
    """The reason names what is missing in the record of another agency."""
    with pytest.raises(ValueError, match=message):
        validate_handle_record(PAPER, payload)


def test_every_record_is_asked_once_and_reported(registry: Registry, documents: Path) -> None:
    """Both registries answer, the command names each identifier and succeeds."""
    registry.answer(f"/dois/{ZENODO}", (200, _datacite()))
    registry.answer(f"/api/handles/{PAPER}?type=URL", (200, _handle(PAPER.upper())))
    result = registry.check(documents)
    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout.splitlines() == [
        f"[ok] {ZENODO}",
        f"[ok] {PAPER}",
        "Checked 1 Zenodo and 1 other unique DOI record(s).",
    ]
    assert registry.requests == [
        (f"/dois/{ZENODO}", "application/json"),
        (f"/api/handles/{PAPER}?type=URL", "application/json"),
    ]


def test_an_unknown_identifier_fails_at_the_first_answer(
    registry: Registry, documents: Path
) -> None:
    """A registry that knows no such record has answered, so nobody asks again."""
    registry.answer(f"/dois/{ZENODO}", (404, {"errors": [{"status": "404"}]}))
    registry.answer(f"/api/handles/{PAPER}?type=URL", (404, {"responseCode": 100}))
    result = registry.check(documents)
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        f"[error] {ZENODO}: DataCite has no record with attributes",
        f"[error] {PAPER}: DOI is not registered (response 100)",
    ]
    assert len(registry.requests) == 2


def test_a_busy_registry_is_asked_again(registry: Registry, documents: Path) -> None:
    """Other states and broken answers are repeated until a good answer arrives."""
    registry.answer(f"/dois/{ZENODO}", (503, b"busy"), (200, b"not json"), (200, _datacite()))
    registry.answer(f"/api/handles/{PAPER}?type=URL", (200, [1, 2]), (200, _handle()))
    result = registry.check(documents, "--retries", "3")
    assert (result.returncode, result.stderr) == (0, "")
    assert len(registry.requests) == 5


def test_a_registry_without_an_answer_fails_the_check(registry: Registry, documents: Path) -> None:
    """The error names the number of attempts and the last cause."""
    registry.answer(f"/dois/{ZENODO}", (503, b"busy"))
    registry.answer(f"/api/handles/{PAPER}?type=URL", (200, [1, 2]))
    result = registry.check(documents, "--retries", "2")
    assert result.returncode == 1
    host = registry.host
    assert result.stderr.splitlines() == [
        f"[error] {ZENODO}: request failed after 2 attempt(s): {host} answered HTTP 503",
        f"[error] {PAPER}: request failed after 2 attempt(s): "
        f"{host} did not answer with a JSON object",
    ]


def test_a_server_that_nobody_vouches_for_is_refused(registry: Registry, documents: Path) -> None:
    """Without trust in its certificate no answer of a server is read."""
    result = run_script(
        TOOL,
        documents,
        *("--datacite", registry.host, "--handles", registry.host, "--retries", "1"),
    )
    assert result.returncode == 1
    assert result.stderr.count("certificate verify failed") == 2
    assert registry.requests == []


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--timeout", "0"), "--timeout must be positive"),
        (("--retries", "0"), "--retries must be at least 1"),
    ],
)
def test_unusable_limits_are_refused(arguments: tuple[str, ...], message: str) -> None:
    """A non-positive timeout or a retry count below one is refused before any request."""
    result = run_script(TOOL, *arguments)
    assert result.returncode == 2
    assert message in result.stderr

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests of the wait for the servers of the browser journeys
"""Start real servers the way the browser jobs do and wait for them with the shared script."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = "tools/wait_for_studio_servers.sh"
#: Every file that starts a server for a browser journey.
STARTERS = (
    "tools/run_studio_browser_journeys.sh",
    ".github/workflows/ci-studio.yml",
    ".github/actions/studio-method-comparison/action.yml",
    ".github/actions/studio-provider-observation/action.yml",
)
_LATE_SERVER = """
import sys, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
time.sleep(float(sys.argv[2]))
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), SimpleHTTPRequestHandler).serve_forever()
"""
#: Arguments: interpreter, server program, port, delay of the server, address that is asked.
_JOB = f"""
set -euo pipefail
"$1" -c "$2" "$3" "$4" > /dev/null 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true; wait "$server" || true' EXIT
bash {SCRIPT} "$server" "$5"
curl --fail --silent --output /dev/null "$5"
echo answered
"""


def _free_port() -> int:
    """Return a port of the loopback interface that nothing listens on."""
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port: int = reserved.getsockname()[1]
    return port


def _job(
    server: str, delay: float, path: str = "", **limits: str
) -> subprocess.CompletedProcess[str]:
    """Start ``server`` in a shell like the one of a job and wait for its answer."""
    port = str(_free_port())
    address = f"http://127.0.0.1:{port}/{path}"
    return subprocess.run(
        ["bash", "-c", _JOB, "job", sys.executable, server, port, str(delay), address],
        capture_output=True,
        check=False,
        cwd=REPOSITORY,
        env={**os.environ, **limits},
        text=True,
        timeout=600,
    )


def test_a_server_that_starts_late_is_awaited() -> None:
    """A start of several seconds, as on a busy host, does not fail the job."""
    done = _job(_LATE_SERVER, 7.0)
    assert (done.returncode, done.stdout, done.stderr) == (0, "answered\n", "")


def test_a_server_that_has_ended_is_reported_at_once() -> None:
    """The job names the server that ended instead of waiting for the whole limit."""
    done = _job("raise SystemExit(3)", 0.0)
    assert done.returncode == 1 and "answered" not in done.stdout
    assert done.stderr.startswith("the server of http://127.0.0.1:")
    assert done.stderr.endswith("/ has ended\n")


def test_an_address_without_an_answer_fails_after_the_limit() -> None:
    """A running server that does not serve the address ends the job with a reason."""
    done = _job(_LATE_SERVER, 0.0, "missing.html", STUDIO_SERVER_WAIT_SECONDS="3")
    assert done.returncode == 1 and "answered" not in done.stdout
    assert done.stderr.endswith("/missing.html within 3 seconds\n")


@pytest.mark.parametrize("arguments", [[], ["1"], ["1", "http://127.0.0.1/", "2"]])
def test_incomplete_arguments_are_refused(arguments: list[str]) -> None:
    """Each server needs its process and its address."""
    done = subprocess.run(
        ["bash", SCRIPT, *arguments],
        capture_output=True,
        check=False,
        cwd=REPOSITORY,
        text=True,
        timeout=60,
    )
    assert done.returncode == 2
    assert done.stderr == "usage: wait_for_studio_servers.sh PID URL [PID URL]...\n"


@pytest.mark.parametrize("starter", STARTERS)
def test_every_job_waits_with_the_shared_script(starter: str) -> None:
    """No job counts its own short attempts, after which it would go on without a server."""
    source = (REPOSITORY / starter).read_text(encoding="utf-8")
    assert f"bash {SCRIPT} " in source
    assert "attempt <= " not in source

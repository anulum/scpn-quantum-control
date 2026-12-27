# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — owned browser network failure acceptance
"""Refuse actual page/network failures while retaining original runtime evidence."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

import pytest
from playwright.sync_api import Error, Page

from tools.studio_browser_journey import (
    loopback_url,
    main,
    run_catalogue_journey,
    run_evidence_journey,
)
from tools.studio_workspace_browser_journey import run_panel_refusal_journey, run_workspace_journey

_CONTENT_TYPES = {
    ".html": "text/html",
    ".js": "application/javascript",
    ".wasm": "application/wasm",
    ".css": "text/css",
}
_TERMINATION_DELAY = """<script>
const parent = Object.getPrototypeOf(Worker.prototype);
const nativePrototype = typeof parent.terminate === 'function' ? parent : Worker.prototype;
const terminate = nativePrototype.terminate;
nativePrototype.terminate = function() {{
  const worker = this;
  const delay = {delay};
  if (delay !== null) setTimeout(() => terminate.call(worker), delay);
}};
</script>"""


@dataclass
class _Faults:
    """Declared transport faults of one owned host and its request counters."""

    preview: Path
    source: str | None
    failing_import: int
    page_error: bool
    external_request: bool
    corrupt_kernel: bool
    worker_termination_delay_ms: int | None
    runtime_start_pause_ms: int
    first_view_delay_s: float
    imports: int = 0
    kernels: int = 0
    views: int = 0

    def built(self, request_path: str) -> tuple[bytes, str] | None:
        """Read a built artifact, with the declared truncation or delay.

        The third program-AD kernel arrives truncated and the first Build view late.

        Parameters
        ----------
        request_path
            Requested path, possibly with a query.

        Returns
        -------
        tuple[bytes, str] | None
            Content and type, or None when the path is outside the preview or missing.

        """
        relative = request_path.split("?", 1)[0].lstrip("/") or "index.html"
        path = (self.preview / relative).resolve()
        if not path.is_relative_to(self.preview.resolve()) or not path.is_file():
            return None
        content = path.read_bytes()
        content_type = _CONTENT_TYPES.get(Path(relative).suffix, "application/octet-stream")
        name = Path(relative).name
        if name.startswith("scpn_quantum_studio_program_ad_wasm") and relative.endswith(".wasm"):
            self.kernels += 1
            if self.corrupt_kernel and self.kernels == 3:
                content = b"owned transport returned a truncated real kernel"
        if name.startswith("BuildView-") and name.endswith(".js"):
            self.views += 1
            if self.views == 1:
                time.sleep(self.first_view_delay_s)
        return content, content_type

    def page_faults(self, content: bytes) -> bytes:
        """Append the declared termination delay, page error and outside request to HTML.

        Parameters
        ----------
        content
            Original HTML bytes.

        Returns
        -------
        bytes
            HTML with the declared fault scripts appended.

        """
        if self.worker_termination_delay_ms != 0:
            delay = json.dumps(self.worker_termination_delay_ms)
            content += _TERMINATION_DELAY.format(delay=delay).encode()
        if self.page_error:
            content += (
                b'<script>setTimeout(()=>{throw new Error("owned page failure")},0);</script>'
            )
        if self.external_request:
            content += b'<script>fetch("http://127.0.0.2:54321/owned-refused-request").catch(()=>{});</script>'
        return content

    def source_faults(self, request_path: str, content: bytes) -> bytes:
        """Pause the module that starts the shared runtime when declared.

        Parameters
        ----------
        request_path
            Requested path of the source server.
        content
            Original module bytes.

        Returns
        -------
        bytes
            Original bytes, after a pause in the browser for the declared module.

        """
        if self.runtime_start_pause_ms and "hostAutoInit" in request_path.split("?", 1)[0]:
            pause = f"await new Promise(resolve => setTimeout(resolve, {self.runtime_start_pause_ms}));\n"
            return pause.encode() + content
        return content


class _FaultHandler(BaseHTTPRequestHandler):
    """Serve original artifacts without modifying repository files."""

    faults: _Faults

    def do_GET(self) -> None:
        """Return built bytes, source bytes or the declared HTTP fault."""
        faults = self.faults
        if faults.source is not None:
            if self.path.startswith("/browser-tests/workspaceStore.native.ts"):
                faults.imports += 1
                if faults.imports == faults.failing_import:
                    self.send_error(503, "Owned native import transport failure")
                    return
            with urlopen(faults.source.rstrip("/") + self.path, timeout=10) as response:
                content = response.read()
                content_type = response.headers.get("Content-Type", "application/octet-stream")
            content = faults.source_faults(self.path, content)
        else:
            served = faults.built(self.path)
            if served is None:
                self.send_error(404)
                return
            content, content_type = served
        if content_type.startswith("text/html"):
            content = faults.page_faults(content)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: object) -> None:
        """Keep request logging out of test output.

        Parameters
        ----------
        format
            Original HTTP request log format.
        args
            Original request log arguments.

        """


@contextmanager
def _serve(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    """Serve a handler on a free loopback port in a daemon thread for one scope.

    Parameters
    ----------
    handler
        Request handler class.

    Yields
    ------
    str
        Bound loopback origin whose server and thread close at scope exit.

    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive()


@contextmanager
def owned_fault_host(
    preview: Path,
    *,
    source: str | None = None,
    failing_import: int = 0,
    page_error: bool = False,
    external_request: bool = False,
    corrupt_kernel: bool = False,
    worker_termination_delay_ms: int | None = 0,
    runtime_start_pause_ms: int = 0,
    first_view_delay_s: float = 0.0,
) -> Iterator[str]:
    """Own a HTTP fixture serving real built bytes and explicit transport failures.

    Parameters
    ----------
    preview
        Original built artifact directory, retained unchanged.
    source
        Optional owned Vite origin forwarding original native source bytes.
    failing_import
        One-based native helper request to refuse with HTTP 503; zero disables.
    page_error
        Emit a genuine uncaught page error after loading the original HTML.
    external_request
        Attempt an HTTP fetch outside the journey's owned authority.
    corrupt_kernel
        Truncate the third actual program-AD response while its predecessor waits.
    worker_termination_delay_ms
        Delay the genuine native Worker termination by this many milliseconds.
        Zero preserves the host; ``None`` withholds termination entirely.
    runtime_start_pause_ms
        Pause the start of the shared runtime in the browser, without any request,
        by this many milliseconds; zero preserves the original module.
    first_view_delay_s
        Deliver the first requested Build view, unchanged, this many seconds late.

    Yields
    ------
    str
        Bound loopback origin whose server and thread close at scope exit.

    """
    faults = _Faults(
        preview,
        source,
        failing_import,
        page_error,
        external_request,
        corrupt_kernel,
        worker_termination_delay_ms,
        runtime_start_pause_ms,
        first_view_delay_s,
    )
    with _serve(type("Handler", (_FaultHandler,), {"faults": faults})) as origin:
        yield origin


@pytest.fixture
def preview_directory() -> Path:
    """Require the actual owned build rather than substitute UI fixtures.

    Returns
    -------
    Path
        Existing production build containing its deployment manifest.

    """
    supplied = os.environ.get("STUDIO_PREVIEW_DIR")
    if supplied is None:
        raise RuntimeError("Supply the actual built Studio directory in STUDIO_PREVIEW_DIR")
    directory = Path(supplied).resolve()
    assert (directory / "deploy-manifest.json").is_file()
    return directory


@pytest.mark.parametrize("scenario", ["catalogue", "evidence"])
@pytest.mark.parametrize("fault", ["page", "external"])
def test_original_journeys_refuse_page_and_external_request_failures(
    preview_directory: Path, scenario: str, fault: str
) -> None:
    """A genuine loaded UI must not pass after an observed runtime failure.

    Parameters
    ----------
    preview_directory
        Actual built Studio artifacts.
    scenario
        Original catalogue or evidence public journey.
    fault
        Page exception or request to an unowned authority.

    """
    with owned_fault_host(
        preview_directory, page_error=fault == "page", external_request=fault == "external"
    ) as origin:
        journey = run_catalogue_journey if scenario == "catalogue" else run_evidence_journey
        with pytest.raises(
            AssertionError, match="owned page failure" if fault == "page" else "outside-preview"
        ):
            journey(origin)


def test_evidence_failure_releases_held_real_kernel_request(preview_directory: Path) -> None:
    """A failed second recomputation closes the pending original request and context.

    Parameters
    ----------
    preview_directory
        Original production build with real program-AD WASM.

    """
    with (
        owned_fault_host(preview_directory, corrupt_kernel=True) as origin,
        pytest.raises(AssertionError),
    ):
        run_evidence_journey(origin)


def test_evidence_journey_observes_the_actual_public_page_audit(
    preview_directory: Path,
) -> None:
    """Public audit callbacks observe each real evidence state without replacing its result."""
    states: list[str] = []

    def audit(page: Page, state: str) -> None:
        """Read the actual mounted evidence editor while the native journey progresses."""
        assert page.get_by_role("region", name="Inspect evidence JSON", exact=True).is_visible()
        states.append(state)

    with owned_fault_host(preview_directory) as origin:
        result = run_evidence_journey(origin, audit=audit)
    assert states == [
        "original-source-real-wasm-match",
        "actual-original-verification-pending",
        "same-id-changed-claim-retains-B-after-delayed-A",
        "altered-source-digest-refused",
        "attested-falsification-retains-source-status",
        "missing-source-schema-seal-visible",
        "malformed-evidence-retains-raw-input",
    ]
    assert result["observations"] == [states[index] for index in (0, 2, 3, 4, 5)]


def test_catalogue_journey_waits_for_delayed_native_worker_closure(
    preview_directory: Path,
) -> None:
    """Keep catalogue routing and recovery valid while native worker closure lags.

    Parameters
    ----------
    preview_directory
        Genuine original Studio build and WASM kernels.

    """
    with owned_fault_host(preview_directory, worker_termination_delay_ms=1000) as origin:
        result = run_catalogue_journey(origin)
    observations = result["observations"]
    assert isinstance(observations, list)
    assert [row["missing_kernel"] for row in observations] == [False, True, False]
    assert all(row["workers"] == 0 for row in observations)


def test_public_dispatch_waits_for_a_view_that_arrives_late(
    preview_directory: Path, tmp_path: Path
) -> None:
    """Accept an undamaged view that the host delivers after the default assertion limit.

    The browser package gives an assertion five seconds. The public dispatcher gives it as long
    as an action, so a slow delivery does not count as a fault of the page.

    Parameters
    ----------
    preview_directory
        Genuine original Studio build and WASM kernels.
    tmp_path
        Directory for the evidence file.

    """
    output = tmp_path / "late-view.json"
    arguments = ["--scenario", "capability_catalogue", "--output", str(output), "--base-url"]
    with owned_fault_host(preview_directory, first_view_delay_s=7.0) as origin:
        code = main([*arguments, origin])
    evidence = json.loads(output.read_text())
    assert code == 0, evidence
    assert [row["missing_kernel"] for row in evidence["observations"]] == [False, True, False]


def test_catalogue_journey_refuses_native_worker_leak(preview_directory: Path) -> None:
    """A route change cannot certify disposal of a genuinely leaked browser worker.

    Parameters
    ----------
    preview_directory
        Genuine original Studio build and WASM kernels.

    """
    with (
        owned_fault_host(preview_directory, worker_termination_delay_ms=None) as origin,
        pytest.raises(AssertionError),
    ):
        run_catalogue_journey(origin)


def test_panel_refusal_journey_waits_for_a_paused_runtime_start(preview_directory: Path) -> None:
    """Judge the original panel although the start of the runtime pauses without a request.

    The source server holds undamaged inputs, so the journey must reach its own verdict on
    the rendered panel. An import during the pause would fail before that, on the still empty
    exports of the shared runtime.

    Parameters
    ----------
    preview_directory
        Actual production build required by the owned host.

    """
    supplied = os.environ.get("STUDIO_WORKSPACE_SOURCE_URL")
    if supplied is None:
        raise RuntimeError("Supply the owned source host in STUDIO_WORKSPACE_SOURCE_URL")
    with (
        owned_fault_host(
            preview_directory, source=loopback_url(supplied), runtime_start_pause_ms=1500
        ) as native,
        pytest.raises(Error, match="Original panel omitted a damaged-source refusal"),
    ):
        run_panel_refusal_journey(native)


def test_failed_journey_records_the_failure_behind_the_missing_counters(tmp_path: Path) -> None:
    """A page that never loads is named beside the counters that are missing because of it.

    Parameters
    ----------
    tmp_path
        Folder of the evidence.

    """
    output = tmp_path / "refused.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server:
        closed = f"http://127.0.0.1:{server.server_port}/"
    arguments = ["--scenario", "workspace_panel_refusal", "--output", str(output)]
    assert main([*arguments, "--base-url", closed]) == 1
    evidence = json.loads(output.read_text(encoding="utf-8"))
    assert evidence["error"].startswith("AssertionError: Missing current-page native owners")
    assert any("ERR_CONNECTION_REFUSED" in text for text in evidence["hidden_failures"])


@pytest.mark.parametrize(
    ("failing_import", "field"), [(1, "native_failure"), (2, "fresh_import_failure")]
)
def test_workspace_import_network_failure_preserves_partial_evidence(
    preview_directory: Path, failing_import: int, field: str
) -> None:
    """Preserve actual native counters and diagnostics after a real HTTP 503.

    Parameters
    ----------
    preview_directory
        Actual production build retaining native UI acceptance.
    failing_import
        First or fresh-context native import request to refuse.
    field
        Original partial-evidence diagnostic field required after failure.

    """
    supplied = os.environ.get("STUDIO_WORKSPACE_SOURCE_URL")
    if supplied is None:
        raise RuntimeError("Supply the owned source host in STUDIO_WORKSPACE_SOURCE_URL")
    source = loopback_url(supplied)
    observed: dict[str, object] = {}
    with (
        owned_fault_host(preview_directory) as preview,
        owned_fault_host(
            preview_directory,
            source=source,
            failing_import=failing_import,
            page_error=True,
            external_request=True,
        ) as native,
        pytest.raises(Error),
    ):
        run_workspace_journey(preview, native, observed)
    assert field in observed
    assert "503" in str(observed[field]) or "Failed to fetch dynamically imported module" in str(
        observed[field]
    )
    assert observed["external_requests"]
    assert observed["page_errors"]
    assert observed["native_v8_coverage"]

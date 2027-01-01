# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — durable asynchronous job recovery tests
"""Exercise persisted submission custody with the installed SDK and a real journal.

Every job here is a job of the SDK's own local mode. A lost handle is produced
by the storage itself: a trigger in the journal's database refuses or never
finishes the write that would have stored it.
"""

import asyncio
import json
import math
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives.containers import SamplerPub
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import RuntimeDecoder, RuntimeEncoder, SamplerV2
from qiskit_ibm_runtime.fake_provider.local_runtime_job import LocalRuntimeJob

from scpn_quantum_control.hardware.async_runner import AsyncHardwareRunner, AsyncJobHandle
from scpn_quantum_control.hardware.provider_job_journal import (
    ProviderJobJournal,
    SubmissionUnknownError,
)
from scpn_quantum_control.hardware.provider_job_lifecycle import (
    cancel_durable_job,
    native_batch_payload,
    native_job_result,
    retain_native_result,
    store_job_results,
)
from scpn_quantum_control.hardware.runner import HardwareRunner

_CHILD_LIMIT_S = 300
_REFUSE_HANDLE = """
CREATE TRIGGER handle_storage BEFORE UPDATE OF provider_job_id ON attempts
BEGIN SELECT RAISE(ABORT, 'storage refused the provider handle'); END;
"""
_NEVER_STORE_HANDLE = """
CREATE VIEW endless AS
WITH RECURSIVE step(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM step) SELECT n FROM step;
CREATE TRIGGER handle_storage BEFORE UPDATE OF provider_job_id ON attempts
BEGIN SELECT count(*) FROM endless; END;
"""
_SUBMIT_IN_CHILD = """
import asyncio, sys
from pathlib import Path
from qiskit import QuantumCircuit
from scpn_quantum_control.hardware.async_runner import AsyncHardwareRunner
from scpn_quantum_control.hardware.provider_job_journal import ProviderJobJournal
from scpn_quantum_control.hardware.runner import HardwareRunner
root = Path(sys.argv[1])
runner = HardwareRunner(use_simulator=True, results_dir=str(root.parent / "results"))
runner.connect()
circuit = QuantumCircuit(1)
circuit.x(0)
circuit.measure_all()
asyncio.run(
    AsyncHardwareRunner(runner).submit_one_async(
        [circuit], shots=16, journal=ProviderJobJournal(root), attempt_id=sys.argv[2]
    )
)
"""


@contextmanager
def journal_database(journal: ProviderJobJournal) -> Iterator[sqlite3.Connection]:
    """Open the journal's own database as a second, independent client."""
    connection = sqlite3.connect(journal.path, isolation_level=None)
    try:
        yield connection
    finally:
        connection.close()


def connected_runner(tmp_path: Path) -> HardwareRunner:
    """Construct and connect the real original local Aer runner and transpiler."""
    runner = HardwareRunner(use_simulator=True, results_dir=str(tmp_path / "results"))
    runner.connect()
    return runner


def measured_one() -> QuantumCircuit:
    """Use the independent deterministic basis-state oracle |1>.

    The name is part of the encoded request, so equal requests need equal names.
    """
    circuit = QuantumCircuit(1, name="measured_one")
    circuit.x(0)
    circuit.measure_all()
    return circuit


def submitted(
    runner: HardwareRunner, journal: ProviderJobJournal, *, shots: int = 16
) -> AsyncJobHandle:
    """Submit one durable request through the facade and return its handle."""
    return asyncio.run(
        AsyncHardwareRunner(runner).submit_one_async(
            [measured_one()], shots=shots, journal=journal, attempt_id=str(uuid4())
        )
    )


def attempt_of(handle: AsyncJobHandle) -> str:
    """Return the attempt that a durable handle is bound to."""
    assert handle.attempt_id is not None
    return handle.attempt_id


def unknown_attempt(runner: HardwareRunner, journal: ProviderJobJournal) -> str:
    """Leave one request for |1> with 16 shots at its uncertain dispatch boundary."""
    identity = str(uuid4())
    journal.prepare(
        identity,
        target=runner.backend_name,
        payload=native_batch_payload([runner.transpile(measured_one())]),
        shots=16,
        experiment="unknown",
        circuits=1,
    )
    journal.begin_submit(identity)
    return identity


def events_of(journal: ProviderJobJournal, attempt_id: str) -> list[dict[str, Any]]:
    """Return the ordered history of one attempt."""
    events = journal.snapshot(attempt_id)["events"]
    assert isinstance(events, list)
    return events


def test_restart_refuses_unknown_submission(tmp_path: Path) -> None:
    """Cold reopen cannot turn a committed uncertain effect into another submit."""
    attempt_id = str(uuid4())
    journal = ProviderJobJournal(tmp_path / "journal")
    journal.prepare(
        attempt_id,
        target="ibm_exact",
        payload=b"native-qpy",
        shots=16,
        experiment="recovery",
        circuits=1,
    )
    journal.begin_submit(attempt_id)
    restored = ProviderJobJournal(tmp_path / "journal")
    assert restored.snapshot(attempt_id)["state"] == "submission_unknown"
    with pytest.raises(SubmissionUnknownError):
        restored.begin_submit(attempt_id)
    runner = AsyncHardwareRunner()
    with pytest.raises(SubmissionUnknownError):
        runner.recover_job(restored, attempt_id)


def test_repeated_reads_keep_one_submission_and_its_counts(tmp_path: Path) -> None:
    """Warm and cold reads return the stored result of one SDK submission."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    attempt_id = str(uuid4())

    async def execute() -> None:
        handle = await async_runner.submit_one_async(
            [measured_one()], shots=32, journal=journal, attempt_id=attempt_id
        )
        retained = runner.retained_job_ids
        assert retained == (handle.job_id,)
        first = await async_runner.wait_for_job_async(handle)
        assert runner.retained_job_ids == ()
        assert first[0].counts is not None
        first[0].counts["1"] = 1
        second = await async_runner.wait_for_job_async(handle)
        assert second[0].counts == {"1": 32}
        cold = async_runner.recover_job(ProviderJobJournal(tmp_path / "journal"), attempt_id)
        third = await async_runner.wait_for_job_async(cold)
        assert third[0].counts == {"1": 32}
        assert third[0].job_id == handle.job_id
        assert runner.retained_job_ids == ()
        assert journal.snapshot(attempt_id)["billing"] == "unknown"
        encoded = next(
            event["observation"]["native_runtime_json"]
            for event in events_of(journal, attempt_id)
            if "native_runtime_json" in event["observation"]
        )
        raw = json.loads(encoded, cls=RuntimeDecoder)
        assert raw[0].data.meas.get_counts() == {"1": 32}

    asyncio.run(execute())


def test_cancelling_a_finished_job_keeps_its_result(tmp_path: Path) -> None:
    """A cancellation that comes too late is recorded and does not win over samples."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    runner.retrieve_job(handle.job_id).result()

    async def execute() -> None:
        cancelled = await async_runner.cancel_job_async(handle)
        assert cancelled["state"] == "cancellation_requested"
        assert cancelled["billing"] == "unknown"
        output = await async_runner.wait_for_job_async(handle)
        assert output[0].counts == {"1": 16}
        completed = events_of(journal, attempt_of(handle))
        terminal = await async_runner.cancel_job_async(handle)
        assert terminal["state"] == "completed"
        assert terminal["events"] == completed
        assert sum(event["state"] == "completed" for event in completed) == 1

    asyncio.run(execute())


def test_a_waiting_job_is_really_cancelled_and_stays_cancelled(tmp_path: Path) -> None:
    """The SDK's confirmation, not the request, makes a cancellation terminal."""
    runner = connected_runner(tmp_path)
    journal = ProviderJobJournal(tmp_path / "journal")
    identity = unknown_attempt(runner, journal)
    release = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as queue:
        queue.submit(release.wait)
        try:
            job = LocalRuntimeJob(
                function=release.wait,
                future=queue.submit(release.wait),
                backend=runner.backend,
                primitive="sampler",
                inputs={"pubs": []},
            )
            journal.bind_job(identity, job.job_id())
            assert cancel_durable_job(job, journal, identity)["state"] == "cancelled"
        finally:
            release.set()
    assert job.cancelled()
    before = journal.snapshot(identity)
    assert cancel_durable_job(job, journal, identity) == before
    assert before["billing"] == "unknown"


def test_a_process_killed_before_the_handle_is_stored_stays_uncertain(tmp_path: Path) -> None:
    """A submission whose process dies cannot be repeated or guessed after a restart."""
    attempt_id = str(uuid4())
    root = tmp_path / "journal"
    journal = ProviderJobJournal(root)
    with journal_database(journal) as database:
        database.executescript(_NEVER_STORE_HANDLE)
    with subprocess.Popen(
        [sys.executable, "-c", _SUBMIT_IN_CHILD, str(root), attempt_id],
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            deadline = time.monotonic() + _CHILD_LIMIT_S
            state: object = None
            while state != "submission_unknown":
                assert child.poll() is None, child.communicate()[1]
                assert time.monotonic() < deadline, f"the child stopped at {state}"
                time.sleep(0.02)
                try:
                    state = journal.snapshot(attempt_id)["state"]
                except KeyError:
                    continue
        finally:
            child.kill()
    assert child.returncode == -signal.SIGKILL
    cold = ProviderJobJournal(root)
    stored = cold.snapshot(attempt_id)
    assert stored["state"] == "submission_unknown"
    assert stored["provider_job_id"] is None
    assert stored["billing"] == "unknown"
    with pytest.raises(SubmissionUnknownError):
        cold.begin_submit(attempt_id)
    with pytest.raises(SubmissionUnknownError):
        AsyncHardwareRunner().recover_job(cold, attempt_id)


def test_a_lost_handle_is_reconciled_with_the_same_job(tmp_path: Path) -> None:
    """A job whose handle could not be stored is found again without a second submit."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    attempt_id = str(uuid4())

    async def submit() -> None:
        await async_runner.submit_one_async(
            [measured_one()], shots=32, journal=journal, attempt_id=attempt_id
        )

    with journal_database(journal) as database:
        database.executescript(_REFUSE_HANDLE)
        with pytest.raises(sqlite3.IntegrityError, match="storage refused"):
            asyncio.run(submit())
        database.execute("DROP TRIGGER handle_storage")
    assert journal.snapshot(attempt_id)["state"] == "submission_unknown"
    (job_id,) = runner.retained_job_ids
    with pytest.raises(SubmissionUnknownError):
        asyncio.run(submit())
    recovered = async_runner.recover_job(journal, attempt_id, provider_job_id=job_id)
    assert recovered.job_id == job_id
    assert runner.retained_job_ids == (job_id,)
    result = asyncio.run(async_runner.wait_for_job_async(recovered))
    assert result[0].counts == {"1": 32}
    assert journal.snapshot(attempt_id)["billing"] == "unknown"


def test_recovery_refuses_changed_native_shots(tmp_path: Path) -> None:
    """A real retained job with an altered public input cannot be rebound."""
    runner = connected_runner(tmp_path)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    runner.retrieve_job(handle.job_id).inputs["options"] = {"default_shots": 32}
    before = journal.snapshot(attempt_of(handle))
    with pytest.raises(ValueError, match="recovered shots differ"):
        AsyncHardwareRunner(runner).recover_job(journal, attempt_of(handle))
    assert journal.snapshot(attempt_of(handle)) == before
    assert runner.retained_job_ids == (handle.job_id,)


@pytest.mark.parametrize(
    ("difference", "message"),
    [
        ("target", "different handle or target"),
        ("payload", "native payload differs"),
        ("bindings", "parameter bindings differ"),
        ("shots", "per-publication shots differ"),
    ],
)
def test_recovery_refuses_another_real_job(tmp_path: Path, difference: str, message: str) -> None:
    """An uncertain request is not bound to a job that asked for something else."""
    runner = connected_runner(tmp_path)
    journal = ProviderJobJournal(tmp_path / "journal")
    identity = unknown_attempt(runner, journal)
    circuit = runner.transpile(measured_one())
    backend = runner.backend
    publication: tuple[Any, ...] = (circuit, None, 16)
    if difference == "target":
        backend = AerSimulator(method="density_matrix")
        assert backend.name != runner.backend_name
    elif difference == "payload":
        idle = QuantumCircuit(1, name="measured_one")
        idle.measure_all()
        publication = (runner.transpile(idle), None, 16)
    elif difference == "bindings":
        rotated = QuantumCircuit(1)
        rotated.rz(Parameter("theta"), 0)
        rotated.measure_all()
        publication = (rotated, [0.5], 16)
    else:
        publication = (circuit, None, 32)
    job = SamplerV2(mode=backend).run([publication])
    runner.retain_job(job)
    before = journal.snapshot(identity)
    with pytest.raises(ValueError, match=message):
        AsyncHardwareRunner(runner).recover_job(journal, identity, provider_job_id=job.job_id())
    assert journal.snapshot(identity) == before


def test_a_route_without_the_job_preserves_the_original_handle(tmp_path: Path) -> None:
    """A lookup that fails after a restart neither resets custody nor submits again."""
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(connected_runner(tmp_path), journal)
    restarted = connected_runner(tmp_path)
    before = journal.snapshot(attempt_of(handle))
    with pytest.raises(RuntimeError, match="hardware mode required"):
        AsyncHardwareRunner(restarted).recover_job(journal, attempt_of(handle))
    assert journal.snapshot(attempt_of(handle)) == before
    assert before["provider_job_id"] == handle.job_id
    assert before["billing"] == "unknown"
    assert restarted.retained_job_ids == ()


def test_native_tuple_publication_recovers_exact_request(tmp_path: Path) -> None:
    """The tuple form of a publication retains exact compiled QPY and shots."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    inputs = runner.retrieve_job(handle.job_id).inputs
    inputs["pubs"] = [(SamplerPub.coerce(inputs["pubs"][0]).circuit, {}, 16)]
    cold = async_runner.recover_job(journal, attempt_of(handle))
    results = asyncio.run(async_runner.wait_for_job_async(cold))
    assert results[0].counts == {"1": 16}


def test_cancelled_awaiter_leaves_one_durable_submission(tmp_path: Path) -> None:
    """Cancelling an awaiter cannot orphan or duplicate the running dispatch."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner, max_concurrent=1)
    journal = ProviderJobJournal(tmp_path / "journal")
    identity = str(uuid4())

    async def execute() -> None:
        with journal_database(journal) as database:
            database.execute("BEGIN IMMEDIATE")
            task = asyncio.create_task(
                async_runner.submit_one_async(
                    [measured_one()], shots=16, journal=journal, attempt_id=identity
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done()
            database.execute("COMMIT")
        with pytest.raises(asyncio.CancelledError):
            await task
        stored = journal.snapshot(identity)
        assert stored["state"] == "submitted"
        assert runner.retained_job_ids == (stored["provider_job_id"],)
        recovered = async_runner.recover_job(journal, identity)
        with pytest.raises(SubmissionUnknownError):
            await async_runner.submit_one_async(
                [measured_one()], shots=16, journal=journal, attempt_id=identity
            )
        assert runner.retained_job_ids == (recovered.job_id,)
        output = await async_runner.wait_for_job_async(recovered)
        assert output[0].counts == {"1": 16}

    asyncio.run(execute())


def test_public_durable_methods_refuse_unbound_or_changed_handles(tmp_path: Path) -> None:
    """No observer, cancel or result call may act through a changed durable handle."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    other = submitted(runner, journal)
    swapped = replace(handle, _job=runner.retrieve_job(other.job_id))
    before = journal.snapshot(attempt_of(handle))

    async def execute() -> None:
        with pytest.raises(ValueError, match="both journal"):
            await async_runner.submit_one_async([measured_one()], journal=journal)
        unbound = AsyncJobHandle(job_id="unbound", runner=runner, experiment="unbound")
        with pytest.raises(ValueError, match="durable handle"):
            await async_runner.observe_job_async(unbound)
        with pytest.raises(ValueError, match="durable handle"):
            await async_runner.cancel_job_async(unbound)
        with pytest.raises(ValueError, match="handle differs"):
            await async_runner.wait_for_job_async(replace(handle, job_id="foreign"))
        with pytest.raises(ValueError, match="native result handle"):
            await async_runner.wait_for_job_async(swapped)
        with pytest.raises(ValueError, match="observation handle"):
            await async_runner.observe_job_async(swapped)
        with pytest.raises(ValueError, match="cancellation handle"):
            await async_runner.cancel_job_async(swapped)
        assert journal.snapshot(attempt_of(handle)) == before
        observed = await async_runner.observe_job_async(handle)
        assert observed["state"] == "submitted"

    asyncio.run(execute())


def test_completed_recovery_checks_route_and_explicit_handle(tmp_path: Path) -> None:
    """Cached completion still binds its original target and provider identity."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    asyncio.run(async_runner.wait_for_job_async(handle))
    other = HardwareRunner(results_dir=str(tmp_path / "other"))
    with pytest.raises(ValueError, match="target differs"):
        async_runner.recover_job(journal, attempt_of(handle), runner=other)
    with pytest.raises(ValueError, match="handle differs"):
        async_runner.recover_job(journal, attempt_of(handle), provider_job_id="foreign")
    terminal = asyncio.run(async_runner.observe_job_async(handle))
    assert terminal["state"] == "completed"


@pytest.mark.parametrize("size", [0, 257])
def test_durable_batch_budget_refuses_before_native_work(tmp_path: Path, size: int) -> None:
    """An inadmissible batch needs neither connected transpiler nor provider effect."""
    runner = HardwareRunner(results_dir=str(tmp_path / "results"))
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    identity = str(uuid4())
    with pytest.raises(ValueError, match="between one and256"):
        asyncio.run(
            async_runner.submit_one_async(
                [measured_one()] * size, journal=journal, attempt_id=identity
            )
        )
    assert runner.retained_job_ids == ()
    with pytest.raises(KeyError):
        journal.snapshot(identity)


def test_late_samples_win_over_a_recorded_cancellation(tmp_path: Path) -> None:
    """A cancellation in the history cannot discard samples that the SDK returns later."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    identity = attempt_of(handle)
    journal.record(identity, "cancelled", {"provider_status": "CANCELLED"})
    assert journal.snapshot(identity)["state"] == "cancelled"
    output = asyncio.run(async_runner.wait_for_job_async(handle))
    assert output[0].counts == {"1": 16}
    final = journal.snapshot(identity)
    assert final["state"] == "completed"
    assert final["billing"] == "unknown"
    events = events_of(journal, identity)
    assert any(event["state"] == "cancelled" for event in events)
    assert any("native_runtime_json" in event["observation"] for event in events)


@pytest.mark.parametrize("late_observation", ["partial", "native", "both"])
def test_completed_native_result_survives_late_observation(
    tmp_path: Path, late_observation: str
) -> None:
    """Retain completed SDK counts and late evidence across cached and cold reads.

    Parameters
    ----------
    tmp_path
        Owned journal and real local Aer result directory.
    late_observation
        Later partial, raw native, or both observations of the original job.

    """
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    identity = str(uuid4())

    async def execute() -> None:
        """Exercise the unchanged installed sampler, then read its durable receipt."""
        handle = await async_runner.submit_one_async(
            [measured_one()], shots=16, journal=journal, attempt_id=identity
        )
        original = await async_runner.wait_for_job_async(handle)
        assert original[0].counts == {"1": 16}
        before = journal.snapshot(identity)
        events = before["events"]
        assert isinstance(events, list)
        encoded = next(
            event["observation"]["native_runtime_json"]
            for event in events
            if "native_runtime_json" in event["observation"]
        )
        if late_observation in {"partial", "both"}:
            with pytest.raises(ValueError, match="batch is incomplete"):
                store_job_results(journal, identity, [])
        if late_observation in {"native", "both"}:
            retain_native_result(journal, identity, json.loads(encoded, cls=RuntimeDecoder))
        retained = journal.snapshot(identity)
        assert retained["state"] == "completed"
        assert retained["payload"] == before["payload"]
        assert retained["payload_sha256"] == before["payload_sha256"]
        assert retained["provider_job_id"] == handle.job_id
        assert retained["billing"] == "unknown"
        late_events = retained["events"]
        assert isinstance(late_events, list)
        assert late_events[: len(events)] == events
        assert len(late_events) == len(events) + (2 if late_observation == "both" else 1)
        cached = await async_runner.wait_for_job_async(handle)
        cold = async_runner.recover_job(ProviderJobJournal(tmp_path / "journal"), identity)
        restored = await async_runner.wait_for_job_async(cold)
        repeated = await async_runner.wait_for_job_async(cold)
        assert cached == restored == repeated == original
        assert journal.snapshot(identity) == retained

    asyncio.run(execute())


def test_a_native_result_with_a_number_that_is_not_finite_is_retained(tmp_path: Path) -> None:
    """Keep a paid result whose metadata hold NaN, as the decoder of its SDK reads it."""
    runner = connected_runner(tmp_path)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    assert handle.attempt_id is not None
    asyncio.run(AsyncHardwareRunner(runner).wait_for_job_async(handle))

    def newest() -> Any:
        """Decode the last native result of the journal."""
        observed = [event["observation"] for event in events_of(journal, str(handle.attempt_id))]
        kept = [row["native_runtime_json"] for row in observed if "native_runtime_json" in row]
        return json.loads(kept[-1], cls=RuntimeDecoder)

    result = newest()
    result[0].metadata["error_estimate"] = float("nan")
    retain_native_result(journal, handle.attempt_id, result)

    assert math.isnan(newest()[0].metadata["error_estimate"])
    assert newest()[0].data.meas.get_counts() == {"1": 16}


def test_a_job_with_its_own_wait_bound_is_read_through_it() -> None:
    """A job of a simulator backend takes the bound in its own result method."""
    job = AerSimulator().run(measured_one(), shots=16)
    identity = job.job_id()
    result = native_job_result(job, 60.0)
    assert result.get_counts() == {"1": 16}
    assert result.job_id == job.job_id() == identity


def test_native_sdk_wire_roundtrip_keeps_original_inputs_recoverable(tmp_path: Path) -> None:
    """The original Runtime wire codec preserves actual PUB and BindingsArray values."""
    runner = connected_runner(tmp_path)
    async_runner = AsyncHardwareRunner(runner)
    journal = ProviderJobJournal(tmp_path / "journal")
    handle = submitted(runner, journal)
    inputs = runner.retrieve_job(handle.job_id).inputs
    received = json.loads(json.dumps(inputs, cls=RuntimeEncoder), cls=RuntimeDecoder)
    assert received["pubs"][0] is not inputs["pubs"][0]
    inputs.update(received)
    recovered = async_runner.recover_job(journal, attempt_of(handle))
    output = asyncio.run(async_runner.wait_for_job_async(recovered))
    assert output[0].counts == {"1": 16}
    assert recovered.job_id == handle.job_id

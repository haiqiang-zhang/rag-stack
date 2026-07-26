"""Reservation lifecycle and attribution, with no CUDA initialization."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag_stack import gpu_isolation, gpu_reservation as module


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    monkeypatch.setattr(module.ctypes, "CDLL", Mock(side_effect=AssertionError("CUDA loading forbidden")))
    monkeypatch.delenv(module.RESERVATION_ENV, raising=False)


def test_reservation_is_opt_in_and_does_not_load_cuda():
    assert module.reservation_from_environment() is None
    module.ctypes.CDLL.assert_not_called()


def test_duplicate_case_selection_rejected_before_acquiring_cuda(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [{"id": "case1", "project": str(tmp_path / "case1")}] }))
    with pytest.raises(SystemExit):
        module.main(["--state", str(tmp_path / "reservation.json"), "--manifest", str(manifest),
                     "--case", "case1", "--case", "case1"])
    module.ctypes.CDLL.assert_not_called()


def test_partial_allocation_failure_releases_every_acquired_context(monkeypatch):
    allocations = module.CudaAllocations.__new__(module.CudaAllocations)
    allocations.held = []
    calls, count = [], [0]

    def call(name, types, *args):
        calls.append((name, args))
        if name == "cuDeviceGetCount":
            args[0]._obj.value = 2
        elif name == "cuDeviceGetUuid_v2":
            args[0]._obj[:] = module.uuid.UUID(int=args[1] + 1).bytes
        elif name == "cuDevicePrimaryCtxRetain":
            args[0]._obj.value = args[1] + 10
        elif name == "cuMemAlloc_v2":
            count[0] += 1
            if count[0] == 2:
                raise RuntimeError("allocation failed")
            args[0]._obj.value = 1000

    monkeypatch.setattr(allocations, "_call", call)
    identifiers = ["GPU-" + str(module.uuid.UUID(int=value)) for value in [1, 2]]
    with pytest.raises(RuntimeError, match="allocation failed"):
        allocations.acquire(identifiers, 64)
    assert allocations.held == []
    assert [args[0] for name, args in calls if name == "cuDevicePrimaryCtxRelease_v2"] == [1, 0]
    assert [args[0].value for name, args in calls if name == "cuMemFree_v2"] == [1000]


def reservation_file(tmp_path, monkeypatch):
    path = tmp_path / "reservation.json"
    record = {"schema_version": 1, "state": "held", "gpu_uuids": ["GPU-A"],
              "process": {"pid": 123, "start_ticks": 456, "uid": os.getuid()}}
    path.write_text(json.dumps(record))
    monkeypatch.setattr(module, "process_identity", lambda pid: dict(record["process"]))
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: (
        b"python\0-m\0rag_stack.gpu_reservation\0--state\0" + os.fsencode(path) + b"\0"
        if str(p) == "/proc/123/cmdline" else original(p)))
    return path, record


def test_reservation_identity_rejects_reused_pid(tmp_path, monkeypatch):
    path, record = reservation_file(tmp_path, monkeypatch)
    assert module.read_reservation(path) == record
    monkeypatch.setattr(module, "process_identity", lambda pid: {**record["process"], "start_ticks": 457})
    with pytest.raises(ValueError, match="identity changed"):
        module.read_reservation(path)


def test_reservation_must_be_expected_service(tmp_path, monkeypatch):
    path, _ = reservation_file(tmp_path, monkeypatch)
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"python\0other-job.py\0")
    with pytest.raises(ValueError, match="expected reservation service"):
        module.read_reservation(path)


@pytest.mark.parametrize("state", ["released", "held"])
def test_released_or_empty_reservation_is_invalid(tmp_path, monkeypatch, state):
    path, record = reservation_file(tmp_path, monkeypatch)
    path.write_text(json.dumps({**record, "state": state, "gpu_uuids": []}))
    with pytest.raises(ValueError):
        module.read_reservation(path)


def test_guard_attributes_holder_but_still_rejects_foreign_process(tmp_path, monkeypatch):
    path, record = reservation_file(tmp_path, monkeypatch)
    monkeypatch.setenv(module.RESERVATION_ENV, str(path))
    outputs = iter(["0, GPU-A, 2000\n", "123, GPU-A, 100\n999, GPU-A, 1900\n"])
    monkeypatch.setattr(gpu_isolation.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(outputs)))
    guard = gpu_isolation.MeasuredGpuIsolation()
    monkeypatch.setattr(guard, "_owned", lambda pid: False)
    sample = guard.sample()
    assert not sample["clear"] and sample["foreign_pids"] == [999]
    assert sample["reservation"] == record


@pytest.mark.parametrize("state,applications", [("waiting", ""), ("held", "")])
def test_guard_rejects_waiting_or_missing_allocation(tmp_path, monkeypatch, state, applications):
    path, record = reservation_file(tmp_path, monkeypatch)
    path.write_text(json.dumps({**record, "state": state}))
    monkeypatch.setenv(module.RESERVATION_ENV, str(path))
    outputs = iter(["0, GPU-A, 0\n", applications])
    monkeypatch.setattr(gpu_isolation.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(outputs)))
    with pytest.raises(gpu_isolation.GpuIsolationError, match="reservation"):
        gpu_isolation.MeasuredGpuIsolation().sample()


def test_guard_rechecks_holder_liveness_on_every_sample(tmp_path, monkeypatch):
    path, record = reservation_file(tmp_path, monkeypatch)
    monkeypatch.setenv(module.RESERVATION_ENV, str(path))
    monkeypatch.setattr(module, "process_identity", Mock(side_effect=FileNotFoundError("holder exited")))
    with pytest.raises(gpu_isolation.GpuIsolationError, match="holder exited"):
        gpu_isolation.MeasuredGpuIsolation().sample()


def test_holder_survives_failed_and_completed_candidates_until_all_cases_finish(tmp_path, monkeypatch):
    projects = [tmp_path / name for name in ["case1", "case2"]]
    for project in projects:
        project.mkdir()
        (project / "summary.json").write_text('{"status":"failed","n_evaluations":27}')
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [{"id": p.name, "project": str(p)} for p in projects]}))
    state_path = tmp_path / "reservation.json"
    held, waits = [], []

    class Allocations:
        def acquire(self, devices, memory_mib):
            assert memory_mib == 64
            held.append(True)
            return list(devices)

        def close(self):
            assert len(waits) == 3
            held.clear()

    class Event:
        def is_set(self):
            return False

        def set(self):
            pytest.fail("No termination signal expected")

        def wait(self, seconds):
            assert held == [True]
            waits.append(seconds)
            if len(waits) == 2:
                (projects[0] / "summary.json").write_text('{"status":"completed","n_evaluations":50}')
                (projects[1] / "summary.json").write_text('{')  # Concurrent/incomplete summary write.
            if len(waits) == 3:
                (projects[1] / "summary.json").write_text('{"status":"completed","n_evaluations":50}')
            assert len(waits) <= 3
            return False

    monkeypatch.setattr(module, "CudaAllocations", Allocations)
    monkeypatch.setattr(module.threading, "Event", Event)
    monkeypatch.setattr(module.signal, "signal", lambda *args: None)
    monkeypatch.setattr(gpu_isolation.MeasuredGpuIsolation, "sample", lambda self: {
        "clear": True, "devices": {"GPU-A": {}}, "foreign_pids": []})
    module.main(["--state", str(state_path), "--manifest", str(manifest),
                 "--case", "case1", "--case", "case2"])
    assert not held and waits == [2, 2, 2]
    assert json.loads(state_path.read_text())["reason"] == "selected_experiments_completed"
    module.ctypes.CDLL.assert_not_called()

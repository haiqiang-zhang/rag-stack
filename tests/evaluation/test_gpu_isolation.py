"""GPU isolation is opt-in, fail-closed, and cannot invent GP observations."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import threading

import pytest

from rag_stack import gpu_isolation as module
from rag_stack.gpu_isolation import GpuIsolationError, MeasuredGpuIsolation


def clear():
    return {"clear": True, "foreign_pids": []}


def busy():
    return {"clear": False, "foreign_pids": [999]}


def test_disabled_guard_never_probes(monkeypatch):
    monkeypatch.delenv(module.ENVIRONMENT_VARIABLE, raising=False)
    probe = Mock(side_effect=AssertionError("GPU probe forbidden"))
    monkeypatch.setattr(module.subprocess, "run", probe)
    assert MeasuredGpuIsolation.from_environment() is None
    probe.assert_not_called()
    monkeypatch.setenv(module.ENVIRONMENT_VARIABLE, "invalid")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        MeasuredGpuIsolation.from_environment()


def test_pid_reuse_does_not_inherit_worker_ownership(monkeypatch):
    processes = {10: {"pid": 10, "ppid": 1, "start_ticks": 1},
                 11: {"pid": 11, "ppid": 10, "start_ticks": 2}}
    monkeypatch.setattr(module, "_process", processes.get)
    guard = MeasuredGpuIsolation(owner_pid=10)
    assert guard._owned(11)
    del processes[11]
    assert guard._owned(11)  # NVML can lag an already-attributed worker exit.
    processes[11] = {"pid": 11, "ppid": 1, "start_ticks": 3}
    assert not guard._owned(11)
    assert not guard._owned(999)


def test_snapshot_separates_own_contexts_from_foreign_jobs(monkeypatch):
    responses = iter(["0, GPU-A, 900\n1, GPU-B, 1500\n", "11, GPU-A, 900\n99, GPU-B, 1500\n"])
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(responses)))
    guard = MeasuredGpuIsolation(owner_pid=10)
    monkeypatch.setattr(guard, "_owned", lambda pid: pid == 11)
    sample = guard.sample()
    assert not sample["clear"]
    assert sample["foreign_pids"] == [99]
    assert sample["unattributed_busy_devices"] == []


@pytest.mark.parametrize("inventory,processes", [("", ""), ("0, GPU-A, 4", "not,csv")])
def test_unreadable_occupancy_is_not_idle(monkeypatch, inventory, processes):
    responses = iter([inventory, processes])
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(responses)))
    with pytest.raises(GpuIsolationError, match="Cannot establish"):
        MeasuredGpuIsolation().sample()


def test_unattributed_gpu_memory_blocks_admission(monkeypatch):
    responses = iter(["0, GPU-A, 1000\n", ""])
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(responses)))
    sample = MeasuredGpuIsolation().sample()
    assert not sample["clear"] and sample["unattributed_busy_devices"] == ["GPU-A"]


def test_wait_restarts_quiet_period_after_contention_or_probe_failure(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    guard = MeasuredGpuIsolation(interval_s=1, quiet_s=2)
    guard.sample = Mock(side_effect=[clear(), busy(), clear(), GpuIsolationError("probe failed"),
                                    clear(), clear(), clear()])
    guard.wait_until_clear()
    assert clock[0] == 6


def test_default_admission_starts_on_first_clear_sample(monkeypatch):
    monkeypatch.setenv(module.ENVIRONMENT_VARIABLE, "1")
    guard = MeasuredGpuIsolation.from_environment()
    guard.sample = Mock(return_value=clear())
    sleep = Mock(side_effect=AssertionError("No quiet-period sleep is allowed"))
    monkeypatch.setattr(module.time, "sleep", sleep)
    guard.wait_until_clear()
    guard.sample.assert_called_once()
    sleep.assert_not_called()


def test_default_admission_waits_only_while_busy(monkeypatch):
    guard = MeasuredGpuIsolation()
    guard.sample = Mock(side_effect=[busy(), clear()])
    sleep = Mock()
    monkeypatch.setattr(module.time, "sleep", sleep)
    guard.wait_until_clear()
    assert guard.sample.call_count == 2
    sleep.assert_called_once_with(guard.interval_s)


def test_foreign_process_before_call_prevents_execution(tmp_path):
    guard = MeasuredGpuIsolation(interval_s=100)
    guard.sample = Mock(return_value=busy())
    called = Mock()
    with pytest.raises(GpuIsolationError, match="before measured call"):
        with guard.watch(tmp_path / "audit.jsonl"):
            called()
    called.assert_not_called()


def test_end_of_call_contention_rejects_success_and_preserves_evidence(tmp_path):
    guard = MeasuredGpuIsolation(interval_s=100)
    guard.sample = Mock(side_effect=[clear(), busy()])
    path = tmp_path / "audit.jsonl"
    with pytest.raises(GpuIsolationError, match="foreign_pids=\\[999\\]"):
        with guard.watch(path):
            result = {"quality": 0.9, "qps": 100}
    assert result["quality"] == 0.9  # Raw result exists, but publication is rejected.
    assert [json.loads(line)["clear"] for line in path.read_text().splitlines()] == [True, False]


def test_transient_contention_is_remembered_after_it_disappears(tmp_path):
    guard = MeasuredGpuIsolation(interval_s=0.01)
    observed = threading.Event()
    count = [0]
    def sample():
        count[0] += 1
        if count[0] == 2:
            observed.set()
            return busy()
        return clear()
    guard.sample = sample
    with pytest.raises(GpuIsolationError, match="during measured call"):
        with guard.watch(tmp_path / "transient.jsonl"):
            assert observed.wait(timeout=2)
    assert count[0] >= 3


def test_observer_failure_is_not_silently_accepted(tmp_path):
    guard = MeasuredGpuIsolation(interval_s=0.01)
    observed = threading.Event()
    count = [0]
    def sample():
        count[0] += 1
        if count[0] == 2:
            observed.set()
            raise RuntimeError("broken sampler")
        return clear()
    guard.sample = sample
    with pytest.raises(GpuIsolationError, match="unsafe_samples=1"):
        with guard.watch(tmp_path / "failed_observer.jsonl"):
            assert observed.wait(timeout=2)


def test_contention_overrides_apparent_oom_but_preserves_shutdown(tmp_path):
    guard = MeasuredGpuIsolation(interval_s=100)
    guard.sample = Mock(side_effect=[clear(), busy()])
    with pytest.raises(GpuIsolationError) as caught:
        with guard.watch(tmp_path / "oom.jsonl"):
            raise RuntimeError("CUDA out of memory")
    assert isinstance(caught.value.__cause__, RuntimeError)
    guard.sample = Mock(side_effect=[clear(), busy()])
    with pytest.raises(KeyboardInterrupt):
        with guard.watch(tmp_path / "stop.jsonl"):
            raise KeyboardInterrupt()


def test_isolation_failure_never_becomes_zero_objectives():
    from rag_stack.controller import _eval_retry_decision, _measured_failure_penalty
    from rag_stack.types import EvalType
    error = GpuIsolationError("CUDA out of memory while foreign processes were observed")
    assert _eval_retry_decision(error) == (EvalType.INVALID, False)
    assert _measured_failure_penalty(error, eval_gt=True) == (EvalType.INVALID, {}, None)


def test_wait_occurs_before_allocating_native_attempt(monkeypatch):
    from rag_stack.controller import Controller

    controller = Controller.__new__(Controller)
    controller.config = {"global": {"max_evaluations": 50}}
    controller._eval_counter = 24
    controller._measured_provider = object()
    controller.optimizer = SimpleNamespace(
        _pending_full_metrics=[], objective_names=["performance", "quality"],
    )
    controller._minimal_metric_set = lambda: None
    controller._ensure_config = Mock()
    guard = SimpleNamespace(wait_until_clear=Mock(side_effect=KeyboardInterrupt))
    monkeypatch.setattr(MeasuredGpuIsolation, "from_environment", lambda: guard)
    with pytest.raises(KeyboardInterrupt):
        controller._evaluate_objectives([{}], ["performance", "quality"], [])
    assert controller._eval_counter == 24
    controller._ensure_config.assert_called_once()

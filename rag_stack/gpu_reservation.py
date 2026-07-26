"""Persistent, idle CUDA allocations for an explicitly reserved experiment.

This is an advisory occupancy marker, not exclusive access control. It executes
no kernels and never signals another process. CUDA is loaded only by the CLI.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import tempfile
import threading
import uuid

RESERVATION_ENV = "RAG_STACK_GPU_RESERVATION_FILE"


def process_identity(pid):
    path = Path(f"/proc/{pid}")
    fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
    if fields[0] in {"Z", "X", "x"}:
        raise ValueError("Reservation process exited")
    return {"pid": pid, "start_ticks": int(fields[19]), "uid": path.stat().st_uid}


def read_reservation(path):
    """Accept only the same user's live, exact reservation process identity."""
    path = Path(path)
    if not path.is_absolute() or path.stat().st_uid != os.getuid():
        raise ValueError("Reservation record must be an absolute path owned by this user")
    value = json.loads(path.read_text())
    if value.get("schema_version") != 1 or value.get("state") not in {"waiting", "held"}:
        raise ValueError("GPU reservation is not active")
    if value["state"] == "held" and (not value.get("gpu_uuids") or
                                      len(set(value["gpu_uuids"])) != len(value["gpu_uuids"])):
        raise ValueError("GPU reservation has no valid device inventory")
    expected = value["process"]
    if process_identity(expected["pid"]) != expected or expected["uid"] != os.getuid():
        raise ValueError("GPU reservation process identity changed")
    command = (Path(f"/proc/{expected['pid']}") / "cmdline").read_bytes().split(b"\0")
    if b"rag_stack.gpu_reservation" not in command or os.fsencode(path) not in command:
        raise ValueError("Recorded PID is not the expected reservation service")
    return value


def reservation_from_environment():
    path = os.environ.get(RESERVATION_ENV)
    return read_reservation(path) if path else None


class CudaAllocations:
    """Own primary contexts and one allocation per device, without launching work."""

    def __init__(self):
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.held = []
        self._call("cuInit", [ctypes.c_uint], 0)

    def _call(self, name, types, *arguments):
        function = getattr(self.driver, name)
        function.argtypes = types
        function.restype = ctypes.c_int
        code = function(*arguments)
        if code:
            raise RuntimeError(f"{name} failed with CUDA error {code}")

    def acquire(self, expected_uuids, memory_mib):
        count = ctypes.c_int()
        self._call("cuDeviceGetCount", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(count))
        devices = []
        for device in range(count.value):
            raw = (ctypes.c_ubyte * 16)()
            self._call("cuDeviceGetUuid_v2", [ctypes.c_void_p, ctypes.c_int], ctypes.byref(raw), device)
            devices.append((device, "GPU-" + str(uuid.UUID(bytes=bytes(raw)))))
        if {identifier for _, identifier in devices} != set(expected_uuids):
            raise ValueError("CUDA-visible devices differ from the requested GPU pool")
        try:
            for device, identifier in devices:
                context, address = ctypes.c_void_p(), ctypes.c_uint64()
                self._call("cuDevicePrimaryCtxRetain", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
                           ctypes.byref(context), device)
                self.held.append((device, context, address, identifier))
                self._call("cuCtxSetCurrent", [ctypes.c_void_p], context)
                self._call("cuMemAlloc_v2", [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t],
                           ctypes.byref(address), memory_mib * 1024 * 1024)
        except BaseException:
            self.close()
            raise
        return [identifier for _, _, _, identifier in self.held]

    def close(self):
        errors = []
        while self.held:
            device, context, address, _ = self.held.pop()
            try:
                self._call("cuCtxSetCurrent", [ctypes.c_void_p], context)
                if address.value:
                    self._call("cuMemFree_v2", [ctypes.c_uint64], address)
            except Exception as exc:
                errors.append(exc)
            finally:
                try:
                    self._call("cuDevicePrimaryCtxRelease_v2", [ctypes.c_int], device)
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise RuntimeError(f"CUDA reservation cleanup failed: {errors}")


def atomic_json(path, value):
    descriptor, temporary = tempfile.mkstemp(prefix=".gpu-reservation-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--memory-mib", type=int, default=64)
    args = parser.parse_args(argv)
    if not args.state.is_absolute() or not 1 <= args.memory_mib <= 256:
        parser.error("Require an absolute state path and 1..256 MiB per device")
    manifest = json.loads(args.manifest.read_text())
    projects = [Path(case["project"]) for case in manifest["cases"] if case["id"] in args.case]
    if len(projects) != len(set(args.case)) or len(args.case) != len(set(args.case)):
        parser.error("Unknown or duplicate case selection")
    args.state.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    os.environ.pop(RESERVATION_ENV, None)  # The holder must not trust its own status file.
    from rag_stack.gpu_isolation import GpuIsolationError, MeasuredGpuIsolation
    guard = MeasuredGpuIsolation()
    record = {"schema_version": 1, "process": process_identity(os.getpid()),
              "memory_mib_per_gpu": args.memory_mib, "cases": args.case,
              "manifest": str(args.manifest), "gpu_uuids": [], "exclusive": False,
              "runs_compute_kernels": False}
    allocations = None
    reason = "requested_stop"

    def publish(state, **extra):
        record.update(state=state, updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(args.state, record)

    with args.state.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish("waiting")
        try:
            while not stop.is_set():
                try:
                    sample = guard.sample()
                except GpuIsolationError as exc:
                    publish("waiting", observation_error=str(exc))
                    stop.wait(1)
                    continue
                if not sample["clear"]:
                    publish("waiting", foreign_pids=sample["foreign_pids"])
                    stop.wait(1)
                    continue
                allocations = CudaAllocations()
                identifiers = allocations.acquire(sample["devices"], args.memory_mib)
                # An intervening launch is never displaced or silently accepted.
                if not guard.sample()["clear"]:
                    allocations.close()
                    allocations = None
                    stop.wait(1)
                    continue
                publish("held", gpu_uuids=identifiers, foreign_pids=[], observation_error=None)
                break
            while not stop.wait(2):
                summaries = []
                for project in projects:
                    try:
                        summaries.append(json.loads((project / "summary.json").read_text()))
                    except (OSError, ValueError):
                        summaries.append({})  # A transient write is never completion.
                if all(summary.get("status") == "completed" and summary.get("n_evaluations") == 50
                       for summary in summaries):
                    reason = "selected_experiments_completed"
                    break
        except BaseException as exc:
            reason = f"error: {type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                if allocations is not None:
                    allocations.close()
            finally:
                publish("released", reason=reason)


if __name__ == "__main__":
    main()

"""Opt-in, sampled GPU isolation for measurements on a shared host.

This observes every GPU exposed by nvidia-smi. It never reserves devices or
signals another process. Enable only for experiments using that whole pool.
"""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time


logger = logging.getLogger("RAG-Stack")
ENVIRONMENT_VARIABLE = "RAG_STACK_MEASURED_GPU_ISOLATION"


class GpuIsolationError(RuntimeError):
    """Unavailable isolation evidence or observed contention, not infeasibility."""


def _process(pid):
    try:
        path = Path("/proc") / str(pid)
        fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
        return {"pid": pid, "ppid": int(fields[1]), "start_ticks": int(fields[19]),
                "uid": path.stat().st_uid, "state": fields[0]}
    except (OSError, ValueError, IndexError):
        return None


class MeasuredGpuIsolation:
    """Wait before allocation; reject a call if any sampled interval is unsafe."""

    def __init__(self, *, owner_pid=None, interval_s=2.0, quiet_s=0.0):
        self.owner_pid = os.getpid() if owner_pid is None else owner_pid
        self.interval_s = interval_s
        self.quiet_s = quiet_s
        self._known_owned = {}

    @classmethod
    def from_environment(cls):
        value = os.environ.get(ENVIRONMENT_VARIABLE, "0")
        if value not in {"0", "1"}:
            raise ValueError(f"{ENVIRONMENT_VARIABLE} must be 0 or 1")
        return cls() if value == "1" else None

    def _owned(self, pid):
        info = _process(pid)
        if info is None:
            # NVML can briefly retain a just-exited worker. A previously
            # observed descendant remains attributable when /proc is gone.
            return pid in self._known_owned
        if self._known_owned.get(pid) == info["start_ticks"]:
            return True
        first = info
        seen = set()
        while info and info["pid"] not in seen:
            seen.add(info["pid"])
            if info["pid"] == self.owner_pid:
                self._known_owned[pid] = first["start_ticks"]
                return True
            if info["ppid"] <= 1:
                break
            info = _process(info["ppid"])
        self._known_owned.pop(pid, None)  # A reused PID is not the old worker.
        return False

    def sample(self):
        def query(columns, kind):
            return subprocess.run(
                ["nvidia-smi", f"--query-{kind}={columns}", "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=5,
            ).stdout

        try:
            from rag_stack.gpu_reservation import reservation_from_environment
            reservation = reservation_from_environment()
            if reservation and reservation["state"] != "held":
                raise ValueError("GPU reservation is not ready")
            reservation_pid = reservation["process"]["pid"] if reservation else None
            inventory = query("index,uuid,memory.used", "gpu")
            applications = query("pid,gpu_uuid,used_gpu_memory", "compute-apps")
            devices = {}
            for row in csv.reader(inventory.splitlines()):
                index, uuid, memory = [value.strip() for value in row]
                devices[uuid] = {"index": int(index), "memory_mib": int(memory)}
            if not devices:
                raise ValueError("No GPU inventory returned")
            processes = []
            for row in csv.reader(applications.splitlines()):
                if not row:
                    continue
                pid, uuid, memory = [value.strip() for value in row]
                if uuid not in devices:
                    raise ValueError("Process GPU is absent from inventory")
                pid = int(pid)
                processes.append({"pid": pid, "gpu_uuid": uuid, "memory_mib": memory,
                                  "owned": self._owned(pid) or pid == reservation_pid,
                                  "reservation": pid == reservation_pid, "process": _process(pid)})
            if reservation and {p["gpu_uuid"] for p in processes if p["reservation"]} != set(reservation["gpu_uuids"]):
                raise ValueError("GPU reservation allocation is missing from the process inventory")
            foreign = sorted({p["pid"] for p in processes if not p["owned"]})
            owned_devices = {p["gpu_uuid"] for p in processes if p["owned"]}
            unexplained = [uuid for uuid, data in devices.items()
                           if uuid not in owned_devices and data["memory_mib"] > 512
                           and not any(p["gpu_uuid"] == uuid for p in processes)]
            return {"clear": not foreign and not unexplained, "devices": devices,
                    "processes": processes, "foreign_pids": foreign,
                    "unattributed_busy_devices": unexplained, "reservation": reservation}
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            raise GpuIsolationError(f"Cannot establish GPU isolation: {type(exc).__name__}: {exc}") from exc

    def wait_until_clear(self):
        """Admit on the first clear sample by default; failed probes never mean idle."""
        since = None
        logged_at = float("-inf")
        while True:
            now = time.monotonic()
            try:
                sample = self.sample()
            except GpuIsolationError as exc:
                sample = {"clear": False, "error": str(exc)}
            since = (now if since is None else since) if sample["clear"] else None
            if since is not None and now - since >= self.quiet_s:
                logger.info("[GPU isolation] admission ready after %.0fs of clear samples", self.quiet_s)
                return
            if now - logged_at >= 30:
                logger.info("[GPU isolation] waiting before candidate allocation: %s", sample)
                logged_at = now
            time.sleep(self.interval_s)

    @contextmanager
    def watch(self, path):
        """Observe startup through provider return, including teardown and judging."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stop = threading.Event()
        violations = []
        with path.open("x", buffering=1) as stream:
            def record():
                try:
                    sample = self.sample()
                except GpuIsolationError as exc:
                    sample = {"clear": False, "error": str(exc)}
                sample["observed_at"] = datetime.now(timezone.utc).isoformat()
                if not sample["clear"]:
                    violations.append(sample)
                stream.write(json.dumps(sample) + "\n")

            def poll():
                try:
                    while not stop.wait(self.interval_s):
                        record()
                except Exception as exc:
                    # An observer crash must never turn a gap into clearance.
                    violations.append({"clear": False, "error": f"Observer failed: {type(exc).__name__}: {exc}"})
                    stop.set()

            record()
            if violations:
                raise GpuIsolationError(f"GPU isolation lost before measured call; evidence={path}")
            worker = threading.Thread(target=poll, name="gpu-isolation", daemon=True)
            worker.start()
            error = None
            try:
                yield
            except BaseException as exc:
                error = exc
                raise
            finally:
                stop.set()
                worker.join()  # Each probe is bounded by subprocess timeouts.
                record()
                if violations and (error is None or isinstance(error, Exception)):
                    pids = sorted({pid for sample in violations for pid in sample.get("foreign_pids", [])})
                    raise GpuIsolationError(
                        f"GPU isolation lost during measured call: foreign_pids={pids}; "
                        f"unsafe_samples={len(violations)}; evidence={path}"
                    ) from error

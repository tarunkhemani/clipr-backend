"""Bounded subprocess execution with process-tree ownership on Windows/POSIX."""
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import os
import math
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence

from app.media.errors import MediaError

_stage_cancel = ContextVar("clipr_stage_cancel", default=None)
_beside_import = ContextVar("clipr_beside_import", default=False)


@contextmanager
def process_scope(cancel):
    """Worker lease loss reaches existing supervised media calls without globals."""
    token = _stage_cancel.set(cancel)
    try:
        yield
    finally:
        _stage_cancel.reset(token)


@contextmanager
def beside_import():
    """Media steps in here belong to a running import, so they leave the render place to previews and Review cut."""
    token = _beside_import.set(True)
    try:
        yield
    finally:
        _beside_import.reset(token)


def current_cancel():
    return _stage_cancel.get()


def check_cancelled():
    """For pauses between media steps and requests, so that they end as soon as nobody waits for their result."""
    cancel = current_cancel()
    if cancel is not None and cancel.is_set():
        raise MediaError("process_cancelled", "Media processing was cancelled.")


class _WindowsJob:
    """Assign a suspended child before it can create descendants; kill on close."""
    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w

        class Basic(c.Structure):
            _fields_ = [("PerProcessUserTimeLimit", c.c_longlong), ("PerJobUserTimeLimit", c.c_longlong), ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", c.c_size_t), ("MaximumWorkingSetSize", c.c_size_t), ("ActiveProcessLimit", w.DWORD), ("Affinity", c.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]
        class IO(c.Structure):
            _fields_ = [(name, c.c_ulonglong) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class Extended(c.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", IO), ("ProcessMemoryLimit", c.c_size_t), ("JobMemoryLimit", c.c_size_t), ("PeakProcessMemoryUsed", c.c_size_t), ("PeakJobMemoryUsed", c.c_size_t)]
        self.c = c
        self.kernel = c.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [c.c_void_p, w.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = w.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.kernel.CloseHandle.argtypes = [w.HANDLE]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise c.WinError(c.get_last_error())
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            error = c.WinError(c.get_last_error())
            self.close()
            raise error

    def attach_and_resume(self, process):
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise self.c.WinError(self.c.get_last_error())
        ntdll = self.c.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [self.c.c_void_p]
        ntdll.NtResumeProcess.restype = self.c.c_long
        if ntdll.NtResumeProcess(int(process._handle)) != 0:
            raise OSError("Could not resume supervised process")

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed: float


def run_process(args: Sequence[str], *, timeout: float = 120, cancel: threading.Event | None = None,
                progress: Callable[[str], None] | None = None, capture_limit: int = 2_000_000,
                monitor: Callable[[], None] | None = None, resource: str = "render") -> ProcessResult:
    from app.storage.resource_service import capacity, current_execution, execution_timeout
    context = current_execution()
    def supervise():
        if context is not None:
            context.check()
        if monitor is not None:
            monitor()
    with capacity("import" if _beside_import.get() and resource == "render" else resource):
        if context is not None:
            context.check(force=True)
        result = run_supervised(args, timeout=execution_timeout(timeout), cancel=cancel, progress=progress,
                              capture_limit=capture_limit, monitor=supervise)
        supervise()
        return result


def run_supervised(args: Sequence[str], *, timeout: float = 120, cancel: threading.Event | None = None,
                progress: Callable[[str], None] | None = None, capture_limit: int = 2_000_000,
                monitor: Callable[[], None] | None = None, stdin=subprocess.DEVNULL, cwd=None, env=None,
                check=True) -> ProcessResult:
    cancel = cancel if cancel is not None else current_cancel()
    if isinstance(args, (str, bytes)) or not args or not math.isfinite(timeout) or timeout <= 0 or capture_limit <= 0:
        raise ValueError("Use a nonempty argument list and a positive timeout")
    if cancel is not None and cancel.is_set():
        raise MediaError("process_cancelled", "Media processing was cancelled.")
    start = time.monotonic()
    process = job = None
    threads = []
    tails = [bytearray(), bytearray()]
    stopped = None
    try:
        if os.name == "nt":
            job = _WindowsJob()
        try:
            process = subprocess.Popen([str(arg) for arg in args], stdin=stdin, cwd=cwd, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False,
                creationflags=(0x00000004 | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0,
                start_new_session=os.name != "nt")
        except FileNotFoundError as error:
            raise MediaError("binary_unavailable", "The media executable is unavailable. Check the configured binary paths.") from error
        if job:
            job.attach_and_resume(process)

        def drain(stream, tail, report):
            pending = b""
            while chunk := stream.read1(4096):
                tail.extend(chunk)
                if len(tail) > capture_limit:
                    del tail[:-capture_limit]
                if report:
                    pending += chunk
                    lines = pending.split(b"\n")
                    pending = lines.pop()[-4096:]
                    for line in lines:
                        try:
                            report(line.decode("utf-8", errors="replace"))
                        except Exception:
                            pass  # A UI observer must not break process supervision.

        for stream, tail, observer in ((process.stdout, tails[0], progress), (process.stderr, tails[1], None)):
            thread = threading.Thread(target=drain, args=(stream, tail, observer), daemon=True)
            thread.start()
            threads.append(thread)
        while process.poll() is None:
            if monitor is not None:
                monitor()  # Raising aborts this process tree before any publication.
            if cancel is not None and cancel.is_set():
                raise MediaError("process_cancelled", "Media processing was cancelled.")
            if time.monotonic() - start >= timeout:
                stopped = MediaError("process_timeout", "Media processing exceeded its time limit.", retryable=True)
                raise stopped
            try:
                process.wait(timeout=min(0.05, timeout))
            except subprocess.TimeoutExpired:
                pass
    except OSError as error:
        raise MediaError("process_start_failed", "The media process could not be started with process-tree supervision.") from error
    finally:
        # Also reap children that outlive a successfully exited parent.
        if job:
            job.close()
        if process:
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            for thread in threads:
                thread.join(timeout=10)
            for stream in (process.stdout, process.stderr):
                if stream:
                    stream.close()
        if stopped is not None:
            stopped.diagnostics = tails[1][-8000:].decode("utf-8", errors="replace")
    result = ProcessResult(process.returncode, tails[0].decode("utf-8", errors="replace"), tails[1].decode("utf-8", errors="replace"), time.monotonic() - start)
    if check and result.returncode:
        raise MediaError("process_failed", "The media process failed.", diagnostics=result.stderr[-8000:])
    return result

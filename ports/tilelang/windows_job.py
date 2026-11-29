"""Keep a smoke command and its compiler descendants in one Windows job."""

import ctypes
from ctypes import wintypes
from contextlib import contextmanager
import subprocess
import sys


@contextmanager
def owned_process(command, **kwargs):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # The wrapper waits until assigned before it can create any descendants.
        wrapper = (
            "import sys, subprocess; "
            "sys.exit(subprocess.call(sys.argv[1:]) if sys.stdin.buffer.read(1) == b'1' else 1)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", wrapper, *command], stdin=subprocess.PIPE, **kwargs
        ) as process:
            try:
                if not kernel.AssignProcessToJobObject(job, int(process._handle)):
                    raise ctypes.WinError(ctypes.get_last_error())
                process.stdin.write(b"1")
                process.stdin.close()
                yield process
            finally:
                kernel.TerminateJobObject(job, 1)
                process.kill()  # Also covers assignment failure.
    finally:
        kernel.CloseHandle(job)

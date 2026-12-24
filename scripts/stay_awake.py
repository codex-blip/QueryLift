"""Keep the laptop awake until another program ends. Does not change any Windows setting.

    .venv/Scripts/python.exe scripts/stay_awake.py <process id>

`full_speed()` keeps the laptop awake only while its own program runs. In a chain of several runs there
is a gap between two of them. With the screen already off, Windows goes to sleep in that gap, and the
chain stops until somebody wakes the laptop. So give this script the id of the shell that runs the chain.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

CONTINUOUS, SYSTEM_REQUIRED = 0x80000000, 0x1
SYNCHRONIZE, FOREVER = 0x00100000, 0xFFFFFFFF


def main() -> None:
    process_id = int(sys.argv[1])
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint]
    kernel32.SetThreadExecutionState.restype = ctypes.c_uint

    process = kernel32.OpenProcess(SYNCHRONIZE, False, process_id)
    if not process:
        sys.exit(f"no process with id {process_id}")
    if not kernel32.SetThreadExecutionState(CONTINUOUS | SYSTEM_REQUIRED):
        sys.exit("Windows refused the request to stay awake")
    print(f"staying awake until process {process_id} ends", flush=True)
    kernel32.WaitForSingleObject(process, FOREVER)
    print("it ended, the laptop may sleep again")


if __name__ == "__main__":
    main()

"""Keep Windows from slowing down our long runs, or from going to sleep during them."""
from __future__ import annotations

import ctypes
import sys


class _PowerThrottling(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control_mask", ctypes.c_ulong), ("state_mask", ctypes.c_ulong)]


def full_speed() -> bool:
    """Turn off power saving for this process only. Returns whether it worked.

    Windows runs programs without a visible window on slow cores at a low clock speed. On our laptop
    that made generation 7 times slower: the GPU sat idle, waiting for Python.
    """
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32")
    continuous, system_required = 0x80000000, 0x1
    kernel32.SetThreadExecutionState(ctypes.c_uint(continuous | system_required))  # stay awake until this program ends
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    execution_speed = 1
    state = _PowerThrottling(1, execution_speed, 0)  # control the execution speed; saving = off
    process_power_throttling = 4
    return bool(kernel32.SetProcessInformation(
        ctypes.c_void_p(kernel32.GetCurrentProcess()), process_power_throttling, ctypes.byref(state), ctypes.sizeof(state)
    ))

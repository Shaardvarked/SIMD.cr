"""Windows supervisor identity for single-use fixture processes."""


def creation_time(proc):
    """Ask the same process handle the supervisor used to wait, even on PID reuse."""
    import ctypes
    from ctypes import wintypes as wt
    times = ctypes.WinDLL("kernel32",use_last_error=True).GetProcessTimes
    times.argtypes = [wt.HANDLE]+[ctypes.POINTER(wt.FILETIME)]*4
    times.restype = wt.BOOL
    fields = [wt.FILETIME() for _ in range(4)]
    if not times(int(proc._handle),*(ctypes.byref(t) for t in fields)):
        raise ctypes.WinError(ctypes.get_last_error())
    return fields[0].dwHighDateTime << 32 | fields[0].dwLowDateTime

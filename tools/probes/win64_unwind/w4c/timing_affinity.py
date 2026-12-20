"""Record the process masks around each Windows timing group on a single-group VM."""

from inventory import require


def selected(original, fixed):
    require(type(original) is int and 0 < original < 2**64, "invalid timing affinity")
    return 1 << (original.bit_length() - 1) if fixed else original


def mask(proc, target=None):
    import ctypes as c
    from ctypes import wintypes as wt

    k = c.WinDLL("kernel32", use_last_error=True)
    handle = int(proc._handle)
    if target is not None:
        apply = k.SetProcessAffinityMask
        apply.argtypes = (wt.HANDLE, c.c_size_t)
        apply.restype = wt.BOOL
        if not apply(handle, target):
            raise c.WinError(c.get_last_error())
    query = k.GetProcessAffinityMask
    query.argtypes = (wt.HANDLE, c.POINTER(c.c_size_t), c.POINTER(c.c_size_t))
    query.restype = wt.BOOL
    allowed, system = c.c_size_t(), c.c_size_t()
    if not query(handle, c.byref(allowed), c.byref(system)):
        raise c.WinError(c.get_last_error())
    require(allowed.value and not allowed.value & ~system.value, "timing affinity readback")
    return allowed.value


def begin(proc, fixed):
    original = mask(proc)
    expected = selected(original, fixed)
    before = mask(proc, expected if fixed else None)
    require(before == expected, "unexpected timing affinity")
    return dict(original=original, before=before)


def finish(proc, record):
    record["after"] = mask(proc)
    require(record["after"] == record["before"], "changed timing affinity")

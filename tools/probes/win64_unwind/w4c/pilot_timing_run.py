"""Windows transport for an admitted, published W4TIME1 schedule.

The caller supplies the verified private runtime and checks the provider's
published preflight. The scheduler and the independent reader own wire order,
challenge derivation and sample validation. Only one packet is in flight.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import groupby
from pathlib import Path
from subprocess import PIPE, Popen
import sys

from inventory import decode, digest, encode, require
from live_image import features
import pilot_timing as timing
import pilot_timing_result as result
import timing_affinity
import timing_calibration
from process_identity import creation_time
from w1a_build import clean_env

REPLY_SECONDS = 60
EXIT_SECONDS = 15


def _image(exe, expected):
    require(
        exe.is_file() and not exe.is_symlink() and digest(exe.read_bytes()) == expected,
        "timing image drift",
    )


@contextmanager
def _child(path, expected, mask, token):
    _image(path, expected)
    exe = path.resolve(strict=True)
    env = clean_env(None if mask == "-" else mask)
    env["W4_TIMING_LAUNCH"] = token
    with Popen([str(exe)], cwd=exe.parent, env=env, stdin=PIPE, stdout=PIPE, stderr=PIPE) as proc:
        try:
            yield proc
            proc.stdin.close()
            status = proc.wait(timeout=EXIT_SECONDS)
            require(status == 0, f"timing child {proc.pid} exit {status}")
            require(not proc.stderr.read(1), "unexpected timing stderr")
            require(not proc.stdout.read(1), "trailing timing output")
        finally:
            # Kill before closing pipes or joining a worker blocked on a read or write.
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=EXIT_SECONDS)
    _image(path, expected)


def _exchange(proc, packet):
    proc.stdin.write(packet)
    proc.stdin.flush()
    return proc.stdout.readline(16384)


def _collect(plan, images, approved, stream):
    tokens = plan.launches()
    hardware, _ = features(approved["cpu"])
    children, births, last_pid = {}, {}, {}
    frequency, end = None, 0
    # A bounded wait on the complete binary exchange includes backpressure
    # from writes larger than a Windows pipe buffer. No packet is prefetched.
    with ThreadPoolExecutor(max_workers=1) as io:
        roster = plan.groups()
        groups = groupby(plan.requests(), key=lambda r: (r.mode, r.case.mask, r.leg))
        for (mode, mask, leg), requests in groups:
            with ExitStack() as group:
                live = {}
                for key, side in roster[mode, mask, leg].items():
                    require(key not in children, "noncontiguous timing mask")
                    expected = approved["images"][side][mode]
                    proc = group.enter_context(_child(images[side][mode], expected, mask, tokens[key]))
                    created = creation_time(proc)
                    require(
                        type(created) is int and last_pid.get(proc.pid, 0) < created < 2**64,
                        "reused timing process",
                    )
                    last_pid[proc.pid] = births[key] = created
                    children[key] = dict(launch=tokens[key], image=expected, pid=proc.pid)
                    if leg:
                        children[key]["affinity"] = timing_affinity.begin(proc, leg.startswith("fixed-"))
                    live[key] = proc
                require(len({p.pid for p in live.values()}) == 2, "same timing process")
                for req in requests:
                    try:
                        raw = io.submit(_exchange, live[req.child], req.packet()).result(REPLY_SECONDS)
                        stream.write(raw)
                        hz, first, last = result._sample(req, raw, children[req.child], hardware)
                        require(first >= end and frequency in (None, hz), "nonsequential timing clock")
                        frequency, end = hz, last
                    except Exception as exc:
                        exc.add_note(f"{req.child} {req.case.key} pair {req.pair}")
                        raise
                if leg:
                    for key, proc in live.items():
                        timing_affinity.finish(proc, children[key]["affinity"])
            for key, proc in live.items():
                children[key].update(status=proc.returncode, stderr="")
    result._processes(plan, children, approved["images"])
    return children, births


def run(plan: timing.Schedule | timing_calibration.Plan, images: dict[str, dict[str, Path]], root: Path) -> dict[str, int]:
    """Return per-launch Windows FILETIMEs for the enclosing provider receipt."""
    require(sys.platform == "win32" and sys.flags.isolated and __debug__, "isolated Windows timing only")
    preflight = root / "preflight.json"
    children = root / "children.json"
    require(
        not root.is_symlink()
        and not preflight.is_symlink()
        and preflight.read_bytes() == plan.preflight
        and not children.exists()
        and not children.is_symlink(),
        "stale timing directory or preflight",
    )
    approved = decode(plan.preflight)
    rebuild = {timing.Schedule: timing.schedule, timing_calibration.Plan: timing_calibration.schedule}
    require(
        plan
        == rebuild[type(plan)](
            **{k: approved[k] for k in ("cpu", "stack", "images", "allocation", "nonce")}
        ),
        "timing schedule drift",
    )
    for side, modes in approved["images"].items():
        for mode, expected in modes.items():
            _image(images[side][mode], expected)
    with (root / "samples.tsv").open("xb") as samples:
        records, births = _collect(plan, images, approved, samples)
    require(preflight.read_bytes() == plan.preflight, "timing preflight changed")
    with children.open("xb") as f:
        f.write(encode(records))
    return births

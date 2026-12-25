"""Pure design for the NEON background-position study. No timer or probe."""
from hashlib import sha256
import json
from random import Random

FIRST = 74001
ROUNDS = 48
RESAMPLES = 2000
DRAW_SEED = 74049001
ROLES = ("IaUD", "IaVD", "IaUE", "IaVE")
JOBS = ("D-H3", "D-H3r", "D-I3r", "C-H3")
PAIRS = tuple(range(6))
# Index 6 is reserved for warmups. Columns are physical X and Y.
OFFSETS = {
    0:  ((0, 0), (0, 0), (0, 4), (0, 16), (0, 44), (0, 64), (0, 0)),
    44: ((44, 44), (44, 44), (44, 4), (44, 16), (0, 44), (44, 64), (44, 44)),
}


def stream(name):
    return Random(f"background-v1/{FIRST}/{name}")


def square(items, rng):
    """One randomized even Williams square. Each ordered neighbor occurs once."""
    n = len(items)
    assert n % 2 == 0
    order = rng.sample(items, n)
    steps = [-i // 2 if i % 2 == 0 else (i + 1) // 2 for i in range(n)]
    return [[order[(start + k) % n] for k in steps] for start in rng.sample(range(n), n)]


def rotations(items, tag):
    rng = stream(tag)
    return [row for _ in range(ROUNDS // len(items)) for row in square(items, rng)]


def launch_blocks():
    """A pair is one host build and assignment. Both contexts run consecutively."""
    rng = stream("launch")
    for _ in range(ROUNDS // 8):
        rows = square(ROLES, rng)
        first = rng.sample([0, 0, 44, 44], 4)
        for mirror in (False, True):
            for i in rng.sample(range(4), 4):
                pairs = []
                for role in rows[i]:
                    reverse = (role in ("IaVD", "IaUE")) ^ mirror
                    h = 44 - first[i] if reverse else first[i]
                    pairs.append([role, h])
                yield pairs


def leads(launches, job, slot):
    """Within each 16 rounds, cross first quartet and first context for every role."""
    rng = stream(f"lead/{job}/{slot}")
    result = [None] * ROUNDS
    for start in range(0, ROUNDS, 16):
        for h in (0, 44):
            chosen = [r for r in range(start, start + 16)
                      if dict(launches[r])["IaUD"] == h]
            for r, label in zip(chosen, rng.sample("AAAABBBB", 8), strict=True):
                result[r] = label
    return result


def schedule():
    launches = list(launch_blocks())
    jobs = rotations(JOBS, "jobs")
    orders = {job: rotations(PAIRS, "pairs/" + job) for job in JOBS}
    lead = {(job, i): leads(launches, job, i) for job in JOBS for i in PAIRS}
    pads = stream("environment")
    pad = [n for _ in range(ROUNDS // 16) for n in pads.sample(range(0, 241, 16), 16)]
    rounds = []
    for r in range(ROUNDS):
        order = stream(f"descriptors/{FIRST+r}")
        work = [dict(job=job, permutation=order.sample(range(16), 16),
                     conditions=[[i, lead[job, i][r]] for i in orders[job][r]])
                for job in jobs[r]]
        rounds.append(dict(seed=FIRST+r, pad=pad[r], pairs=launches[r], work=work))
    return rounds


def bootstrap():
    rng = Random(DRAW_SEED)
    return [[rng.randrange(ROUNDS) for _ in range(ROUNDS)] for _ in range(RESAMPLES)]


def design_files():
    longer = dict(zip(JOBS, stream("extra").sample("AABB", 4), strict=True))
    items = {"schedule.json": schedule(), "longer.json": longer, "draws.json": bootstrap()}
    return {k: (json.dumps(v, sort_keys=True, separators=(",", ":")) + "\n").encode()
            for k, v in items.items()}


if __name__ == "__main__":
    for filename, payload in design_files().items():
        print(sha256(payload).hexdigest(), filename)

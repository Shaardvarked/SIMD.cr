"""E4's lengths per band and element size: r11's list against r12's.

r11: by bytes up to 4 KiB; P-AB's element lengths above.
r12: B5 by bytes too: 4 KiB and one element more, 8 KiB and one element
less, 8 KiB, 16 KiB, 64 KiB and one element less, 64 KiB, 256 KiB, 1 MiB
and 8 MiB. Lengths from 256 bytes are also timed at offset 8 (P-AB).
Usage: python3 -I lengths_r12.py
"""
from collections import Counter

PAB = [1, 2, 3, 4, 8, 16, 17, 23, 31, 32, 33, 47, 63, 64, 100, 127, 128,
       255, 256, 257, 1000, 1023, 1024, 4095, 4096, 8192, 16384]
BANDS = ["B1", "B2a", "B2b", "B3", "B4", "B5"]
KIB = 1024


def band(b):
    if b < 16:
        return "B1"
    if b < 32:
        return "B2a"
    if b < 64:
        return "B2b"
    if b < 256:
        return "B3"
    if b <= 4096:
        return "B4"
    return "B5"


def upto4k(s):
    out = {n for n in range(1, 64) if n * s <= 63}
    for b in range(64, 241, 16):
        n = b // s
        out |= {n - 1, n, n + 1}
    out.add(255 // s)
    out |= {n for n in PAB if 256 <= n * s <= 4096}
    out |= {3072 // s, 4096 // s - 1, 4096 // s}
    return {n for n in out if n >= 1}


def r11(s):
    return upto4k(s) | {n for n in PAB if n * s > 4096}


def r12(s):
    b5 = [4 * KIB // s + 1, 8 * KIB // s - 1, 8 * KIB // s, 16 * KIB // s,
          64 * KIB // s - 1, 64 * KIB // s, 256 * KIB // s, KIB * KIB // s,
          8 * KIB * KIB // s]
    return upto4k(s) | set(b5)


for name, fn in (("r11", r11), ("r12", r12)):
    for s in (1, 2, 4, 8):
        lens = fn(s)
        c = Counter(band(n * s) for n in lens)
        row = " ".join(f"{b}={c.get(b, 0):3d}" for b in BANDS)
        b5 = sorted(n * s for n in lens if band(n * s) == "B5")
        print(f"{name} {s}B: {len(lens):3d} lengths  {row}  B5 bytes {b5}")

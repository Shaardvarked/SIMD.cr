"""E4's lengths per band and element size: r10's list against r11's.

r10: every length from 1 to 64 elements, every length up to 255 bytes,
and P-AB's lengths.
r11: by bytes. Every length to 63 bytes; in B3 each multiple of 16 bytes
from 64 to 240, one element less and one more, and the longest length
under 256 bytes; P-AB's lengths from there, plus 3 KiB, and 4 KiB and one
element less. Lengths from 256 bytes are also timed at offset 8 (P-AB).
Usage: python3 -I lengths_r11.py
"""
from collections import Counter

PAB = [1, 2, 3, 4, 8, 16, 17, 23, 31, 32, 33, 47, 63, 64, 100, 127, 128,
       255, 256, 257, 1000, 1023, 1024, 4095, 4096, 8192, 16384]
BANDS = ["B1", "B2a", "B2b", "B3", "B4", "B5"]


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


def r10(s):
    return set(range(1, 65)) | {n for n in range(1, 256) if n * s <= 255} | set(PAB)


def r11(s):
    out = {n for n in range(1, 64 // s + 1) if n * s <= 63}
    for b in range(64, 241, 16):
        n = b // s
        out |= {n - 1, n, n + 1}
    out.add(255 // s)
    out |= {n for n in PAB if n * s >= 256}
    out |= {3072 // s, 4096 // s - 1, 4096 // s}
    return {n for n in out if n >= 1}


for name, fn in (("r10", r10), ("r11", r11)):
    for s in (1, 2, 4, 8):
        lens = fn(s)
        c = Counter(band(n * s) for n in lens)
        offs = sum(1 for n in lens if n * s >= 256)
        row = " ".join(f"{b}={c.get(b, 0):3d}" for b in BANDS)
        b4 = sorted(n * s for n in lens if band(n * s) == "B4")
        print(f"{name} {s}B: {len(lens):3d} lengths (+{offs} at offset 8)  {row}  B4 bytes {b4[0]}..{b4[-1]}, above 2 KiB: {sum(1 for b in b4 if b > 2056)}")

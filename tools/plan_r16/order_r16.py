"""Round 13 fixtures (X13.1, X13.7): numbers, not timings.

X13.7: three identical implementations, A, the incumbent I, and B, timed in
one round each in a fixed order, where a position costs 1, 1.05 and 1.1025
times as much. Cyclic rotation biases the median round ratio; following each
order with its reverse, and taking the median in log space, doesn't.

X13.1: a band whose per-length ratios (reference/loop) are 0.94, 1.05, 1.05:
E2 rejects it (one length below 0.96); D3's band median is 1.05 and no length
is below 0.92, so without a terminal rejection the loop qualifies again.

Usage: python3 -I order_r16.py
"""
import math
from statistics import median

COST = [1.0, 1.05, 1.1025]


def ratios(orders, inc, cand):
    out = []
    for o in orders:
        out.append(COST[o.index(inc)] / COST[o.index(cand)])
    return out


def logmedian(xs):
    return math.exp(median(math.log(x) for x in xs))


cyclic5 = ["AIB", "IBA", "BAI", "AIB", "IBA"]
cyclic6 = ["AIB", "IBA", "BAI"] * 2
balanced = []
for o in ["AIB", "IBA", "BAI"]:
    balanced += [o, o[::-1]]

for name, orders in (("cyclic, 5 rounds", cyclic5), ("cyclic, 6 rounds", cyclic6),
                     ("each order then its reverse, 6 rounds", balanced)):
    ia, ib = ratios(orders, "I", "A"), ratios(orders, "I", "B")
    print(f"{name:40s} I/A median {median(ia):.5f} log {logmedian(ia):.5f}   "
          f"I/B median {median(ib):.5f} log {logmedian(ib):.5f}")

band = [0.94, 1.05, 1.05]
print(f"X13.1 band {band}: E2 rejects: {min(band) < 0.96}; D3 median {median(band):.2f}, "
      f"veto below 0.92: {min(band) < 0.92}; qualifies without a terminal rejection: "
      f"{median(band) >= 1.04 and min(band) >= 0.92}")

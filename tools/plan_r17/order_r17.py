"""Round 14 fixture (X14.1): numbers, not timings.

Identical implementations timed once per round in a fixed order, each
position with its own cost. r16's rule, each order followed by its reverse,
balances three competitors with geometric costs (order_r16.py) but not four
with costs 1.05, 1, 1, 1.05: the review's six orders give the incumbent I a
log-median of 1.05 against B. Complete blocks, every cyclic rotation of one
base order and the reverse of each (2N rounds), give 1.0 for every pair and
any costs: a pair keeps one offset d across the rotations, and reversing maps
each log ratio log c[p] - log c[p+d] to its negative at another p.

Usage: python3 -I order_r17.py
"""
import math
import random
from statistics import median


def logmedian(xs):
    return math.exp(median(math.log(x) for x in xs))


def ratio(orders, cost, a, b):
    return [cost[o.index(a)] / cost[o.index(b)] for o in orders]


cost = [1.05, 1.0, 1.0, 1.05]
review = ["IABC", "CBAI", "ABCI", "ICBA", "BCIA", "AICB"]
print("review's six orders:", {c: round(logmedian(ratio(review, cost, "I", c)), 5) for c in "ABC"})
plus = review + ["CIAB", "BAIC"]
print("plus CIAB, BAIC:   ", {c: round(logmedian(ratio(plus, cost, "I", c)), 5) for c in "ABC"})


def complete_block(base):
    rots = [base[i:] + base[:i] for i in range(len(base))]
    return [o for r in rots for o in (r, r[::-1])]


block = complete_block("IABC")
print("complete block (8):", {c: round(logmedian(ratio(block, cost, "I", c)), 5) for c in "ABC"})

rng = random.Random(14)
worst = 0.0
for n in range(2, 9):
    names = "IABCDEFG"[:n]
    for _ in range(200):
        c = [math.exp(rng.uniform(-0.2, 0.2)) for _ in range(n)]
        orders = complete_block(names)
        for x in names[1:]:
            worst = max(worst, abs(math.log(logmedian(ratio(orders, c, "I", x)))))
print(f"complete blocks, 2-8 competitors, 200 random cost sets each: max |log ratio| {worst:.2e}")

cells = 63651
for k, rounds in ((2, 4), (3, 6), (4, 8)):
    print(f"{k} implementations x {rounds} rounds x 2 ms x {cells} cells: {k * rounds * 0.002 * cells / 60:.1f} runner-minutes")

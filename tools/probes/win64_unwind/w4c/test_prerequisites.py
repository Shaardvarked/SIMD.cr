"""Exercise the prerequisite matrix without requiring a private archive or Windows."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prerequisites as p
from pair_sources import TREES


def fixture():
    # Include both boundaries, and repeated length 16 with a different input.
    inputs = {p.ROUTES: {side:{} for side in TREES},
              p.THRESHOLDS: {"thresholds": [[n] for n in (1, 7, 8, 15, 16, 16, 17)]}}
    sources = {key:p._seal(key) for key in (p.ROUTES, p.THRESHOLDS, p.CONTROL)}
    processes = p.processes()
    return dict(processes=processes, scopes={
        f"{pair}/paired/S1": p._cases(pair, "S1", inputs, sources, processes)
        for pair in p.PAIRS})


def inventory(c1=0x38001000, xcr=0xe6):
    return p.cpu.inventory("AuthenticAMD", 1, [7,c1,0,0xc0030020,0,0,0,xcr])


class Prerequisites(unittest.TestCase):
    def test_independent_p_and_eligible_masks(self):
        plan = fixture()
        schedule = p.schedule(plan, TREES, inventory(), "A")
        self.assertFalse(schedule["executed"] or schedule["qualification_credit"])
        self.assertEqual(schedule["status"], "planned")
        self.assertEqual(set(schedule["builds"]), {"h0-p/S1/H0","h0-p/S1/P","p-g/S1/P","p-g/S1/G"})
        self.assertEqual(len(schedule["static"]), 4)
        rows = plan["processes"]
        self.assertEqual(len(rows), 18)
        self.assertEqual([(r["side"], r["mask"]) for r in rows[::2]],
                         [("H0",None), ("P",None), ("P","f16c"), ("P",None), ("P","f16c"),
                          ("G",None), ("G","f16c"), ("G","fma"), ("G","fma,f16c")])
        self.assertEqual([r["trace"] for r in rows], [False,True]*9)
        assigned = []
        for i, r in enumerate(rows):
            launch = schedule["launches"][f"{r['experiment']}/S1/{i}"]
            assigned.extend(launch["cases"])
            self.assertEqual(launch["build"], f"{r['experiment']}/S1/{r['side']}")
            self.assertEqual("avx512" in launch["effective"], i < 14)
            self.assertEqual(r["records_per_eligible_backend"], 262144 if i < 14 else 32)
            self.assertEqual(r["sweep"], 65536 if i < 14 else 0)
            self.assertEqual(r["AVX512"], "avx512" if i < 14 else "reject")
        self.assertCountEqual(assigned + schedule["static"], [uid for rows in plan["scopes"].values() for uid in rows])
        self.assertEqual(p.counts(plan)["keys"], dict(selection=4, stream=64, thresholds=112,
                                                      reject=8, **{"direct-sweep":14}))

    def test_partial_host_preserves_static_only(self):
        for host, missing in ((inventory(0x38000000),"fma"), (inventory(0x18001000),"f16c"),
                              (inventory(xcr=6),"avx512")):
            result = p.schedule(fixture(), TREES, host, "A")
            self.assertEqual(result["status"], "held_host_cap")
            self.assertEqual(result["missing"], [missing])
            self.assertFalse(result["launches"])
            self.assertEqual(len(result["static"]), 4)
            host["features"].append(missing)
            with self.assertRaisesRegex(ValueError, "CPUID"):
                p.schedule(fixture(), TREES, host, "A")

    def test_thresholds_cover_each_input_in_order(self):
        rows = fixture()["scopes"]["p-g/paired/S1"]
        for i, wanted in ((10, {"scalar":[0,1],"avx2_f16c_fma":[2,3],"avx512":[4,5,6]}),
                          (12, {"scalar":[0,1,2,3],"avx512":[4,5,6]}),
                          (14, {"scalar":[0,1],"avx2_f16c":[2,3,4,5,6]}),
                          (16, {"scalar":list(range(7))})):
            subset = [r for r in rows.values() if r["coordinates"].get("launch")==i
                      and r["key"][4:6]==["FP16.dot_f32","thresholds"]]
            for backend in ("Auto", "AVX512"):
                actual = {r["route"]:r["coordinates"]["indices"] for r in subset
                          if r["coordinates"]["backend"] == backend}
                self.assertEqual(actual, wanted if backend=="Auto" else
                                 ({"avx512":list(range(7))} if i<14 else {}))
        # Both operations, plain and traced, in each of four groups.
        avx2 = Counter((r["key"][1], r["mask"], r["key"][5], r["hosts"])
                       for r in rows.values() if r["route"].startswith("avx2"))
        self.assertEqual(avx2, {("P",None,"thresholds",2):4, ("G",None,"thresholds",2):4,
                                ("G","fma","stream",2):4, ("G","fma","thresholds",2):4})

    def test_reject_relabelled_or_partial_rows(self):
        rows = fixture()["scopes"]["p-g/paired/S1"]
        p._check_scope(rows, deepcopy(rows))
        uid = next(k for k,r in rows.items() if r["key"][1]=="P" and r["key"][5]=="thresholds")
        for change in ("key", "hosts", "coordinates", "trace", "missing"):
            bad = deepcopy(rows)
            row = bad[uid]
            if change=="key":
                row["key"][0] = "h0-p"
            elif change=="hosts":
                row["hosts"] = True  # equal to 1 in Python
            elif change=="coordinates":
                row["coordinates"]["indices"].reverse()
            elif change=="trace":
                row["coordinates"]["trace"] = 0
            else:
                del bad[uid]
            with self.assertRaisesRegex(ValueError, "paired obligation"):
                p._check_scope(rows, bad)

    def test_capacity_requires_separate_allocations_on_the_same_stack(self):
        plan = fixture()
        lanes = {lane: dict(stack="a", schedule=p.schedule(plan, TREES, inventory(), lane))
                 for lane in ("first", "repeat")}
        self.assertFalse(p.capacity(plan, lanes)["a"]["held_host_cap"])
        lanes["repeat"]["stack"] = "b"
        split = p.capacity(plan, lanes)
        for stack in ("a", "b"):
            self.assertEqual(len(split[stack]["held_host_cap"]), 24)
        lanes["repeat"]["schedule"] = p.schedule(plan, TREES, inventory(xcr=6), "repeat")
        self.assertEqual(len(p.capacity(plan, lanes)["b"]["held_host_cap"]), 198)
        lanes["repeat"]["schedule"]["allocation"] = "first"
        with self.assertRaisesRegex(ValueError, "repeated planning allocation"):
            p.capacity(plan, lanes)
        del lanes["repeat"]
        launch = next(iter(lanes["first"]["schedule"]["launches"].values()))
        launch["cases"].append(launch["cases"][0])
        with self.assertRaisesRegex(ValueError, "duplicate planned"):
            p.capacity(plan, lanes)

    def test_digest_before_decompression(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"obligations").mkdir()
            (root/"obligations/obligations.json.gz").write_bytes(b"wrong input")
            with self.assertRaisesRegex(ValueError, "unexpected Gate B obligations"):
                p.reconcile(root, 'unknown')

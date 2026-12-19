"""Local controls for the separate approval, sealed pair, observations and residuals."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls
import entry_adapter
import entry_admission
import entry_baseline
import entry_scope
from gate_policy import seal
import inventory as inv
import pilot_admission as admission
import pilot_compare as compare
import pilot_plan
import pilot_static


class Authorization(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(
            repository=inv.REPOSITORY,
            branch=inv.BRANCH,
            source=inv.SOURCE,
            head="a" * 40,
            tree="b" * 40,
            workflow="c" * 64,
            event="push",
            attempt=1,
            run=99,
        )

    def test_separate_approval(self):
        pins = entry_admission.manifest()
        with patch.object(entry_admission, "manifest", return_value=pins):
            policy = admission.registration(self.ctx)["policy"]
            contract = policy["contract"]
            profile = pins["profiles"][contract["profile"]]
            profile.pop("pilot_approval", None)
            profile["entry_approval"] = seal(contract)
            reg = admission.registration(self.ctx)
            with self.assertRaisesRegex(ValueError, "no paired execution approval"):
                admission.check_approval(reg, self.ctx)
            profile["pilot_approval"] = seal(contract)
            reg = admission.registration(self.ctx)
            policy = reg["policy"]
            parent = "e" * 40
            before = dict(policy, checkout=dict(policy["checkout"], head=parent))
            message = "[w4-pilot] " + seal(before)
            tree = self.ctx["tree"]
            with (
                patch.object(inv, "checkout", return_value=policy["checkout"]),
                patch.object(inv, "git", side_effect=[message, parent, tree]),
            ):
                admission.check_approval(reg, self.ctx)
            for args in [
                (message, "f" * 40, tree),
                (message, parent, "d" * 40),
                (message.replace("pilot", "entry"), parent, tree),
                (message + " extra", parent, tree),
            ]:
                with self.assertRaises(ValueError):
                    admission.marker(policy, *args)
            self.assertFalse(contract["qualification_credit"])
            self.assertFalse(contract["timing"])
            self.assertNotEqual(contract["products"]["H1"], contract["products"]["pilot"])

    def test_dispatch_and_attempt(self):
        for name in ("[w4-entry]", "[w4-pilot-build]"):
            self.assertIs(entry_adapter.protocol(name), entry_adapter.ENTRY)
        self.assertIs(entry_adapter.protocol("[W4-PILOT] abc").admission, admission)
        wf = (inv.ROOT / inv.WORKFLOW).read_text()
        self.assertIn("[w4-pilot]", wf.split("Register the approved entry")[0])
        for lane in inv.LANES:
            self.assertIn("[w4-pilot]", wf.split("\n  " + lane + ":\n")[1].split("    name:")[0])
        for change in (
            dict(attempt=2),
            dict(event="workflow_dispatch"),
            dict(branch="main"),
        ):
            with self.assertRaises(ValueError):
                admission.registration(dict(self.ctx, **change))

    def test_no_whole_side_substitution(self):
        a = entry_adapter.entry_campaign.Schedule(b"first", {}, {})
        self.assertNotEqual(
            pilot_plan.challenge("a" * 64, "H1", a),
            pilot_plan.challenge("a" * 64, "pilot", a),
        )
        with self.assertRaises(ValueError):
            pilot_plan.bind({}, {}, {}, "a" * 64, {"pilot": a})
        with self.assertRaises(ValueError):
            compare.compare({}, {"first": a}, {"first": {}})

    def test_same_inputs_separate_products(self):
        def plan(key):
            status = dict(image=key, batches=[1, 2])
            return dict(
                status={"S1": dict(grid=status, frozen=deepcopy(status))},
                paths={
                    "S1": dict(
                        approved=key,
                        mode="S1",
                        manifest="input",
                        cpu={},
                        assigned={},
                        held={},
                        grid=[],
                        trials=[{"n": 527}],
                    )
                },
                baseline=dict(
                    images=dict(modes={"S1": dict(image=key, seal=key)}),
                    programs={"S1": [dict(image=key, seal=key, request=key, phase=4)]},
                    numerical={"S1": dict(image=key, assignment=key, batches=[1, 2])},
                    public_images={"S1": key},
                    value_images={"S1": key},
                ),
            )

        left, right = plan("left"), plan("right")
        pilot_plan._same_inputs("S1", left, right)
        for fields in [
            ("status", "S1", "grid", "batches"),
            ("status", "S1", "frozen", "image"),
            ("paths", "S1", "trials"),
            ("paths", "S1", "approved"),
            ("baseline", "numerical", "S1", "batches"),
            ("baseline", "programs", "S1", 0, "phase"),
            ("baseline", "images", "modes", "S1", "seal"),
            ("baseline", "value_images", "S1"),
        ]:
            bad = deepcopy(right)
            node = bad
            for key in fields[:-1]:
                node = node[key]
            node[fields[-1]] = "left"
            with self.assertRaises(ValueError):
                pilot_plan._same_inputs("S1", left, bad)


class Observations(unittest.TestCase):
    def test_edited_and_unedited_exit_accounting(self):
        def result(edited):
            # Distribute the totals in one row to isolate cross-side checks from the per-mode reader.
            counts = dict(
                bodies=1128,
                simulated=588,
                perturbations=799,
                os_requests=208256 if edited else 208229,
                late=294 if edited else 321,
                wrong_states=2586 if edited else 2717,
            )
            pilots = {
                m: {k: dict(exits=[2], late=[], wrong_states=0) for k in admission.WRONG}
                for m in controls.MODES
            }
            if not edited:
                for k, n in admission.WRONG.items():
                    pilots["S1"][k].update(wrong_states=n, late=[1])
            return dict(
                counts={"S1": counts},
                pilots=pilots,
                affected={m: {"sibling": [2]} for m in controls.MODES},
            )

        a, b = result(False), result(True)
        compare.recovery(a, b)
        for field, value in (("wrong_states", 1), ("late", [1]), ("exits", [])):
            bad = deepcopy(b)
            bad["pilots"]["S1"][next(iter(admission.WRONG))][field] = value
            with self.assertRaises(ValueError):
                compare.recovery(a, bad)
        b["affected"]["M1"]["sibling"] = [3]
        with self.assertRaises(ValueError):
            compare.recovery(a, b)

    def test_four_edited_families(self):
        log = entry_baseline._Recovery()
        for mode in controls.MODES:
            log.pilots[mode] = {k: dict(wrong_states=0, late=[]) for k in admission.WRONG}
        replies = {m: dict(rows=0, wrong=0) for m in controls.MODES}
        log.finish(replies, edited=True)
        with self.assertRaisesRegex(ValueError, "no native reproduction"):
            log.finish(replies)
        log.pilots["M3"][next(iter(admission.WRONG))]["late"] = [1]
        with self.assertRaisesRegex(ValueError, "uncorrected pilot"):
            log.finish(replies, edited=True)

    def test_path_and_status_disagreement(self):
        paths = dict(
            results={
                str(i): dict(order=[1, 3], counts=[1], output="out", route="fast") for i in range(140)
            },
            grid=list(range(140)),
            held={},
            assigned={},
        )
        a = dict(
            paths=paths,
            status=dict(frozen={"status": 1}, grid=dict(values={"status": 1})),
        )
        self.assertEqual(compare._within_mode("S1", a, deepcopy(a)), 140)
        for key in ("counts", "output", "order", "route"):
            b = deepcopy(a)
            b["paths"]["results"]["0"][key] = "altered"
            with self.assertRaises(ValueError):
                compare._within_mode("S1", a, b)
        for group in ("frozen", "grid"):
            b = deepcopy(a)
            if group == "grid":
                b["status"][group]["values"] = {}
            else:
                b["status"][group] = {}
            with self.assertRaises(ValueError):
                compare._within_mode("S1", a, b)

    def test_only_reviewed_structural_vectors_may_differ(self):
        scope = entry_scope.scopes()
        init = {k: inv.digest(v) for k, v in compare.live_bind.constants().items()}
        start = {k: seal([k == "trace", [init, init]]) for k in ("plain", "trace")}
        plans = {}

        def result(side):
            v = {}
            modes = {}
            plans[side] = {"baseline": {"images": {"modes": modes}}}
            for mode, rows in scope.items():
                modes[mode] = {"positions": side}
                for uid, row in rows.items():
                    name, path, kind, _ = row["key"][4:]
                    if name in pilot_static.EDITED and path in ("object", "recovery"):
                        v[uid] = side
                    elif path == "live":
                        v[uid] = seal([row["expected"], [row["coordinates"], side, start]])
                    elif kind in ("synthetic", "numerical", "direct_abi"):
                        v[uid] = "match"
            fields = "cpu numerical statuses vdp intervals matrix public_extra sinks held status_checks standalone"
            return dict(dict.fromkeys(fields.split(), {}), values=v, launches=dict(seal=side))

        a, b = result("H1"), result("pilot")
        report = compare.values(a, b, scope, plans)
        self.assertEqual(report["structural"], 56)
        for kind in ("synthetic", "numerical", "direct_abi", "static"):
            bad = deepcopy(b)
            key = next(
                u
                for u, r in scope["S1"].items()
                if r["key"][6] == kind and (r["key"][5] == "live" or b["values"].get(u) == "match")
            )
            bad["values"][key] = "changed"
            with self.assertRaises(ValueError):
                compare.values(a, bad, scope, plans)

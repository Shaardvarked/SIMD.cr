"""Build-only scope, source selection, and paired comparison are independently checked."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commission
import inventory
from inventory import digest, encode
import pair_sources
import path_plan
import path_sites
import pilot_commission as pc
import pilot_sources as sources
from test_gate_policy import Campaign


class PilotBuild(Campaign):
    def setUp(self):
        super().setUp()
        self.source["event"] = self.ctx["event"] = "push"
        self.ref = pc.entry_products.reference()
        self.stack = self.pins["profiles"][self.ref["profile"]]

    def test_only_dedicated_message(self):
        self.assertTrue(pc.requested(pc.MESSAGE))
        self.assertTrue(commission.observer_campaign(pc.MESSAGE))
        self.assertFalse(pc.requested("[w4-build-only] [w4-observers]"))
        for tag in ("[w4-entry]", "[w4-baseline]", "[w4-pair]", "[w4-diagnostic]", "extra"):
            with self.assertRaises(ValueError):
                pc.requested(pc.MESSAGE + " " + tag)
        for invalid in (pc.TAG, pc.MESSAGE.upper(), pc.MESSAGE.replace("[w4-observers] ", "")):
            with self.assertRaises(ValueError):
                pc.requested(invalid)

    def test_profile_required_before_build(self):
        record = self.inventory("first")
        self.assertEqual(pc.admit(record, self.pins), self.ref)
        record["context"] = dict(record["context"], event="workflow_dispatch")
        with self.assertRaisesRegex(ValueError, "push"):
            pc.admit(record, self.pins)
        other = self.inventory("first")
        other["stack"] = next(
            p["stack"] for k, p in self.pins["profiles"].items() if k != self.ref["profile"]
        )
        with self.assertRaisesRegex(ValueError, "profile"):
            pc.admit(other, self.pins)

    def test_reject_prior_widening_placement(self):
        current = sources.fixture()["patch"]
        old = current.replace(
            "+      fp16_to_f32_avx2_f16c(dst + done, (SIMD::X86.finish_win64_avx; src + done), rem)",
            "+      SIMD::X86.finish_win64_avx\n+      fp16_to_f32_avx2_f16c(dst + done, src + done, rem)",
        )
        old = old.replace("+30,14", "+30,15").replace("+65,7", "+66,7").replace("+73,7", "+74,7")
        self.assertNotEqual(current, old)
        with pair_sources.repository() as (git, head), self.assertRaisesRegex(ValueError, "pilot source mismatch"):
            sources._trees(git, head, old.encode())

    def test_private_exports(self):
        self.assertEqual(sources.verify(), sources.SIDES)
        sides = {}
        for side, tree in sources.SIDES.items():
            dest = self.root / side
            self.assertEqual(sources.export(dest, side=side), tree)
            folder = dest / "p-g/G/src"
            sides[side] = {
                p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()
            }
            with self.assertRaises(FileExistsError):
                sources.export(dest, side=side)
        h1, pilot = sides["H1"], sides["pilot"]
        self.assertEqual(h1.keys(), pilot.keys())
        modified = [f for f in h1 if h1[f] != pilot[f]]
        self.assertEqual(len(modified), 2)
        self.assertEqual(
            sum(
                pilot[f].count(b"finish_win64_avx") - h1[f].count(b"finish_win64_avx") for f in modified
            ),
            6,
        )
        with self.assertRaisesRegex(ValueError, "unknown pilot side"):
            sources.export(self.root, side="G")

    def test_no_execution_or_historical_replay_override(self):
        data = sources.fixture()
        self.assertFalse(data["execution_authorized"] or data["qualification_credit"])
        with self.assertRaisesRegex(ValueError, "build-only"):
            pc.public_process.build_observers(None, None, None, None, None, side="pilot")

    def test_substitution_rejected_at_both_layers(self):
        changed = sources.fixture()["patch"].replace("finish_win64_avx", "other_call", 1)
        with (
            pair_sources.repository() as (git, head),
            self.assertRaisesRegex(ValueError, "pilot source mismatch"),
        ):
            sources._trees(git, head, changed.encode())
        wrong = self.root / "wrong.xz"
        wrong.write_bytes(sources.FIXTURE.read_bytes() + b"\0")
        with patch.object(sources, "FIXTURE", wrong), self.assertRaisesRegex(ValueError, "unreviewed"):
            sources.fixture()

    def test_sites_relocated_without_reassignment(self):
        fixture = sources.fixture()
        count = moved = 0
        for mode, old in path_sites.manifest().items():
            new = fixture["paths"]["modes"][mode]
            self.assertEqual(old["kernels"].keys(), new["kernels"].keys())
            self.assertEqual(
                {k for k, v in old["kernels"].items() if v != new["kernels"][k]}, set(path_plan.PILOTS)
            )
            self.assertEqual(old["sites"].keys(), new["sites"].keys())
            for key, site in old["sites"].items():
                other = new["sites"][key]
                self.assertEqual(dict(site, ordinal=other["ordinal"]), other)
                count += 1
                moved += site != other
            self.assertNotEqual(fixture["shapes"]["H1"][mode], fixture["shapes"]["pilot"][mode])
        self.assertEqual((count, moved), (450, 23))

    def test_build_uses_both_trees_and_removes_private_copies(self):
        roots = []

        def capture(folder, *, runtime, source):
            side = folder.parent.name
            self.assertEqual(source.parts[-6:], (side, "p-g", "G", "tools", "probes", "win64_unwind"))
            src = source.parents[2] / "src"
            self.assertTrue((source / "w1b_probe.cr").is_file())
            self.assertTrue(src.is_dir())
            self.assertFalse(src.is_relative_to(self.root))
            roots.append((side, src, runtime))

        builds = self.enterContext(patch.object(pc.observers, "build"))
        public = self.enterContext(patch.object(pc.public_process, "commission"))
        guard = self.enterContext(patch.object(pc.guards, "commission"))
        self.enterContext(patch.object(pc.capture, "build", side_effect=capture))
        with redirect_stdout(StringIO()):
            pc.build(self.root, self.inventory("first"), dict(self.pins, guard_runtime={}))
        for method in (builds, public):
            self.assertEqual([row.kwargs["side"] for row in method.call_args_list], ["H1", "pilot"])
        self.assertEqual(guard.call_count, 2)
        self.assertEqual([r[0] for r in roots], ["H1", "pilot"])
        for _, src, runtime in roots:
            self.assertFalse(src.exists() or runtime.exists())

    def test_no_observer_reuse(self):
        ref = self.ref["all_images"]
        trial = {k: (v if k == "guard/S1" else digest(k.encode())) for k, v in ref.items()}
        pc.check_images(trial, ref)
        for key in ref:
            wrong = dict(trial)
            wrong[key] = ref[key] if key != "guard/S1" else "0" * 64
            with self.assertRaises(ValueError):
                pc.check_images(wrong, ref)
        with self.assertRaises(ValueError):
            pc.check_images({}, ref)

    def test_both_archives_required_and_never_earn_credit(self):
        outputs = {}
        for i, lane in enumerate(inventory.LANES, 1):
            raw = encode(self.inventory(lane))
            listing = encode({inventory.MEMBER: digest(raw)})
            path = self.root / (lane + ".zip")
            with ZipFile(path, "x") as z:
                z.writestr(inventory.MEMBER, raw)
                z.writestr("files.json", listing)
            outputs[lane] = dict(
                w4_inventory=raw.decode().strip(),
                w4_listing=digest(listing),
                artifact=str(i),
                digest="sha256:" + digest(path.read_bytes()),
            )

        def outcome(ctx, lane, experiment, row):
            self.assertEqual(experiment, "build")
            return dict(conclusion="success", vm=lane, job_id=row["artifact"])

        def inspect(root, record):
            self.assertEqual((root / inventory.MEMBER).read_bytes(), encode(record))
            return dict(
                inventory=record,
                matched_profile=True,
                fixture=sources.SHA,
                sides=deepcopy(sources.SIDES),
            )

        self.enterContext(patch.object(commission.gate_jobs, "outcome", side_effect=outcome))
        self.enterContext(patch.object(pc, "inspect", side_effect=inspect))
        with redirect_stdout(StringIO()):
            result = commission.replay(self.root, self.ctx, outputs, observers=True, paired=True)
        self.assertEqual(result["schema"], pc.SCHEMA)
        self.assertFalse(result["executed"] or result["qualification_credit"] or result["differences"])
        with self.assertRaises(ValueError):
            commission.replay(self.root, self.ctx, outputs, paired=True)
        with self.assertRaises(ValueError):
            commission.replay(
                self.root, self.ctx, {"first": outputs["first"]}, observers=True, paired=True
            )
        rows = result["reviews"]
        for side in sources.SIDES:
            broken = deepcopy(rows)
            broken["repeat"]["sides"][side] = "changed"
            self.assertEqual(commission.compare(broken), [side])
        rows["repeat"]["fixture"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fixture"):
            commission.compare(rows)

    def test_layout_provenance_and_library_parity(self):
        record = self.inventory("first")
        out = self.root / "capture"
        out.mkdir()
        (out / inventory.MEMBER).write_bytes(encode(record))
        (out / "files.json").write_bytes(encode({}))
        imports = self.pins["crystal_imports"][record["stack"]["crystal_sha256"]]
        tables = {}
        for side in sources.SIDES:
            (out / side / "images").mkdir(parents=True)
            tables[side] = dict(images={}, libraries=dict(imports, extra="a" * 64))
            for role, filename in pc.capture.ROLES.items():
                for mode in pc.controls.MODES:
                    key = role + "/" + mode
                    tables[side]["images"][key] = {}
                    layout = out / side / "layouts" / key
                    layout.mkdir(parents=True)
                    name = "D:/work/" + side + "/p-g/G/tools/probes/win64_unwind/" + filename
                    cmd = dict(
                        command=["crystal", "build", name],
                        link=dict(cwd=f"D:/cache/{side}/{key}/module"),
                    )
                    (layout / "inputs.json").write_bytes(encode(cmd))

        def read(folder, *, stack, baseline):
            self.assertTrue(baseline)
            self.assertEqual(stack, record["stack"])
            return tables[folder.parent.name]

        self.enterContext(patch.object(pc.layout, "verify", side_effect=read))
        self.enterContext(patch.object(pc, "_observers", return_value={}))
        self.enterContext(patch.object(pc, "check_layouts", side_effect=lambda report, *_: report))
        evidence = pc.inspect(out, record)
        self.assertEqual({k: v["source"] for k, v in evidence["sides"].items()}, sources.SIDES)
        row = out / "pilot/layouts/startup/M3/inputs.json"
        original = row.read_bytes()
        for field in (b"work/pilot", b"cache/pilot"):
            self.assertIn(field, original)
            row.write_bytes(original.replace(field, field.replace(b"pilot", b"H1")))
            with self.assertRaisesRegex(ValueError, "source or cache"):
                pc.inspect(out, record)
        row.write_bytes(original)
        tables["pilot"]["libraries"]["extra"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "different side libraries"):
            pc.inspect(out, record)

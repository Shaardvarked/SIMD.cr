"""Exercise real commissioning ZIP transport and result separation without a Windows host."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commission as run
from inventory import encode, digest
from test_gate_policy import Campaign


class Commission(Campaign):
    def setUp(self):
        super().setUp()
        self.outputs = {}
        self.enterContext(patch.object(run.inv,"actions_context",return_value=self.ctx))
        self.enterContext(patch.object(run.gate_jobs,"outcome",side_effect=self.outcome))
        self.enterContext(patch.object(run,"inspect",side_effect=self.checked))
        for lane in ("first","repeat"):
            inventory = encode(self.inventory(lane))
            listing = encode({"inventory.json":digest(inventory)})
            path = self.root/(lane+".zip")
            with ZipFile(path,"x") as archive:
                archive.writestr("inventory.json", inventory)
                archive.writestr("files.json", listing)
            self.outputs[lane] = dict(artifact="1" if lane=="first" else "2",
                digest="sha256:"+digest(path.read_bytes()), w4_inventory=inventory.decode().strip(),
                w4_listing=digest(listing))

    def outcome(self, ctx, lane, experiment, row):
        self.assertEqual((ctx,experiment),(self.ctx,"build"))
        return dict(conclusion="success",vm=lane,job_id=row["artifact"])

    def checked(self, root, record, *, observers=False):
        self.assertFalse(observers)
        self.assertEqual((root/"inventory.json").read_bytes(),encode(record))
        return dict(inventory=record,matched_profile=False,layouts=dict(libraries={"a":"b"}),
                    helpers="helper", public_images={"S1":"a"},value_images={"M3":"b"},
                    pairs={"h0-p/S1/H0":dict(fingerprint="observed",build=record["allocation"])})

    def replay(self):
        with redirect_stdout(StringIO()):
            return run.replay(self.root,self.ctx,self.outputs)

    def test_discovery_never_qualifies_and_drift_is_visible(self):
        result = self.replay()
        self.assertFalse(result["executed"] or result["qualification_credit"])
        self.assertEqual(result["differences"],[])
        for key in ("stack","allocation","helpers","libraries","public_images/S1","value_images/M3","pairs/h0-p/S1/H0"):
            rows = deepcopy(result["reviews"])
            row = rows["repeat"]
            if key == "allocation":
                row["inventory"]["allocation"] = rows["first"]["inventory"]["allocation"]
            elif key=="stack":
                row["inventory"]["stack"]["image_version"] = "other"
            elif key=="helpers":
                row["helpers"] = "other"
            elif key=="libraries":
                row["layouts"]["libraries"]["a"] = "other"
            elif key.startswith("pairs/"):
                row["pairs"]["h0-p/S1/H0"]["fingerprint"] = "other"
            else:
                family, mode = key.split("/")
                row[family][mode] = "other"
            self.assertEqual(run.compare(rows),[key])

    def test_metadata_and_archives_are_bound_outside_the_payload(self):
        for name in ("digest","w4_listing","w4_inventory"):
            with self.subTest(name=name),patch.dict(self.outputs["repeat"],{name:self.outputs["first"][name]}), \
                    self.assertRaises(ValueError):
                self.replay()
        for identity in (dict(conclusion="cancelled"),dict(conclusion="success",vm="same", job_id="8")):
            with patch.object(run.gate_jobs,"outcome",return_value=identity),self.assertRaises(ValueError):
                self.replay()

    def test_windows_build_calls_no_control_or_measurement(self):
        root = self.root/"first"
        def inventory(out):
            out.mkdir()
            (out/"inventory.json").write_bytes(encode(self.inventory("first")))
        def capture(dest, *, runtime):
            self.assertFalse(runtime.is_relative_to(root))
            raise RuntimeError("build error")
        with patch.dict(os.environ,GITHUB_JOB="first",GITHUB_OUTPUT=str(self.root/"env")), \
                patch.object(run.inv,"collect",side_effect=inventory), \
                patch.object(run.public_process,"commission"), patch.object(run.commission_pairs,"build"), \
                patch.object(run.capture,"build",side_effect=capture), \
                patch.object(run.controls,"collect") as controls, patch.object(run.gate_driver,"collect") as measure:
            with self.assertRaisesRegex(RuntimeError,"build error"):
                run.build(root)
            controls.assert_not_called()
            measure.assert_not_called()
            self.assertFalse((root/"files.json").exists())

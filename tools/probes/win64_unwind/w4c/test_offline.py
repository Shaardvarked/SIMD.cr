"""Trust boundary between the independently selected review and local preparation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline as o


class Aggregate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"review.zip"
        context = dict(repository=o.inv.REPOSITORY, source=o.inv.SOURCE, branch=o.inv.BRANCH, attempt=1)
        reviews = {lane: dict(assignment=dict(stack="test"), layouts=dict(libraries={}),
                              fixtures=dict(direct=dict(challenge=lane, process=dict(result=lane))))
                   for lane in o.inv.LANES}
        self.review = dict(context=context, stage="awaiting native layout review",
                           controls_approved=False, qualification_credit=False, reviews=reviews,
                           observations={lane:dict(allocation=lane) for lane in o.inv.LANES},
                           producers={lane:{} for lane in o.inv.LANES})
        self.sha = self.save()
        self.assertEqual(o.read_review(self.path, self.sha), self.review)

    def save(self, *, extra=False):
        with ZipFile(self.path, "w") as z:
            z.writestr("w4_layouts.json", o.encode(self.review))
            if extra:
                z.writestr("extra", b"x")
        return o.controls.sha(self.path)

    def test_wrong_zip_or_stage(self):
        self.review["qualification_credit"] = True
        altered = self.save()
        with self.assertRaisesRegex(ValueError, "unreviewed aggregate"):
            o.read_review(self.path, self.sha)
        with self.assertRaisesRegex(ValueError, "wrong discovery"):
            o.read_review(self.path, altered)
        with self.assertRaisesRegex(ValueError, "aggregate contents"):
            o.read_review(self.path, self.save(extra=True))

    def test_controls_pins_follow_the_reviewed_producer(self):
        ctx = dict(head="1"*40, tree="2"*40)
        with patch.object(o.inv, "git", side_effect=[ctx["tree"], o.inv.SOURCE, '{"old":true}']) as git:
            self.assertEqual(o.producer_pins(ctx), {"old":True})
            git.assert_called_with("cat-file", "blob", ctx["head"]+":tools/probes/win64_unwind/w4c/w4_manifest.json")
        for head, replies in (("HEAD",[]), (ctx["head"],["3"*40]), (ctx["head"],[ctx["tree"],"4"*40])):
            with self.subTest(head=head, replies=replies), patch.object(o.inv, "git", side_effect=replies), \
                    self.assertRaisesRegex(ValueError, "controls producer tree"):
                o.producer_pins(dict(ctx,head=head))

    def test_missing_lane_or_duplicate_allocation(self):
        self.review["observations"]["repeat"]["allocation"] = "first"
        with self.assertRaisesRegex(ValueError, "reused allocation"):
            o.read_review(self.path, self.save())
        del self.review["producers"]["first"]
        with self.assertRaisesRegex(ValueError, "missing discovery lane"):
            o.read_review(self.path, self.save())

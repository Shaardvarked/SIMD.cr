"""Real x86 encodings and synthetic Windows command receipts for the pair driver."""
from copy import deepcopy
from pathlib import Path, PureWindowsPath as Win
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prerequisite_driver as driver
from inventory import digest
import test_libraries as fixtures


class PairImages(unittest.TestCase):
    def setUp(self):
        self.link = fixtures.Libraries("test_preflight")
        self.link.setUp()
        self.addCleanup(self.link.doCleanups)

    def test_staged_sources(self):
        root = self.link.root
        helper = root/"src/simd/half_float.cr"
        helper.parent.mkdir(parents=True)
        helper.write_bytes(b"test")
        selectors = {"inputs":{"src/simd/half_float.cr":digest(b"test")}}
        source = driver.build.install(root, driver.build.harness(), selectors)
        companion = source/"prerequisite"
        self.assertTrue((companion/"entry.cr").is_file())
        self.assertTrue((source/"w4c/prerequisite_identity.c").is_file())
        self.assertEqual({name:digest((companion/name).read_bytes()) for name in driver.build.GATE_B},
                         driver.build.COMPANION)
        changed = {n for n,v in driver.build.GATE_B.items() if driver.build.COMPANION[n] != v}
        self.assertEqual(changed, {"numeric_prerequisite.cr"})
        self.assertEqual((companion/"../../../../src/simd/half_float.cr").resolve(strict=True), helper)
        helper.write_bytes(b"drift")
        with self.assertRaisesRegex(ValueError, "selection source"):
            driver.build.install(root, driver.build.harness(), selectors)

    def test_companion_float32_identity(self):
        static = driver.static
        Body, Operand = static.production.Body, static.production.Operand
        ordinary = bytes.fromhex("69040000")
        companion = bytes.fromhex("6a040000")
        names = sorted(static.kernels(dict.fromkeys(static.layout.TARGETS)))
        self.assertEqual(len(names), 6)
        for mode in driver.build.capture.MODES:
            ref = Operand(8, "Float32.class:type_id", mode.startswith("M"), 0, 0, "literal", ordinary)
            literal = mode in ("M1", "M2", "M3", "S4")
            initial = (ref,) if literal else ()
            frozen = {n:Body(n, 2, b"code", initial, b"unwind") for n in names}
            expected = static.companion_reference(mode, frozen)
            revised = (ref._replace(content=companion),) if literal else ()
            for name in names:
                self.assertEqual(frozen[name].refs, initial)
                self.assertEqual(expected[name], frozen[name]._replace(refs=revised))
            wrong = [(ref,)]
            if literal:
                wrong = [(), (ref, ref), (ref._replace(offset=1),), (ref._replace(kind="mutable_data"),),
                         (ref._replace(name="Float64.class:type_id"),), (ref._replace(content=companion),),
                         (ref._replace(external=not ref.external),)]
            for refs in wrong:
                changed = dict(frozen)
                changed[names[0]] = frozen[names[0]]._replace(refs=refs)
                with self.assertRaisesRegex(ValueError, "Float32 type ID"):
                    static.companion_reference(mode, changed)

    def test_linked_companion_type_id(self):
        from test_production import Production
        static = driver.static
        fixture = Production()
        fixture.setUp()
        old, current = bytes.fromhex("69040000"), bytes.fromhex("6a040000")
        literal = fixture.data_fixture(b"\x8b\x05", b"\xc3", "Float32.class:type_id", old, old)
        base = static.production._body(fixture.main, fixture.exports)
        ordinary = static.kernels(dict.fromkeys(static.layout.TARGETS, base))
        expected = static.companion_reference("S4", ordinary)
        fixture.frozen = {fixture.root:next(iter(expected.values()))}
        linked = fixture.image.sections[2]
        for stale in (old, bytes.fromhex("6c040000")):
            literal.data = linked.data = stale
            with self.assertRaisesRegex(ValueError, "COFF differs"):
                fixture.inspect()
        literal.data = current
        with self.assertRaisesRegex(ValueError, "literal"):
            fixture.inspect()
        linked.data = current
        row = fixture.inspect()[fixture.root]
        self.assertEqual(row["sites"][0]["sha256"], digest(current))
        fixture.text.data = fixture.text.data[:2]+bytes(4)+fixture.text.data[6:]
        with self.assertRaisesRegex(ValueError, "named destination"):
            fixture.inspect()

    def test_companion_leaf_conversion(self):
        # The M2/M3 direct helper ends at RET with alignment up to the next function.
        for side, conversion in (("H0", "c4e27913c0"), ("P", "62f27d0813c0")):
            def check(hexcode, relocations=None):
                data = bytes.fromhex(hexcode)
                sec = SimpleNamespace(data=data, frames={}, relocs=relocations or {})
                sym = SimpleNamespace(offset=0, section=sec, limit=lambda:len(data))
                driver.observer._outlined(sym, side)

            code = "0fb7c1c5f96ec0"+conversion+"c3"
            check(code+"6690")
            for altered in (code[:-2], code+"c3", code.replace("0fb7c1", "0fb7c2"),
                            code.replace("13c0", "13c1"), code[:-2]+"50c3"):
                with self.assertRaisesRegex(ValueError, "outlined conversion leaf"):
                    check(altered)
            with self.assertRaisesRegex(ValueError, "outlined conversion leaf"):
                check(code, {3:None})

    def test_private_runtime(self):
        root = self.link.root
        work = root/"scratch"
        work.mkdir()
        binary = "probe.exe"
        for name in (binary, "gc.dll", "iconv-2.dll", "probe.map"):
            (work/name).write_bytes(name.encode())
        runtime = {name:digest(name.encode()) for name in ("gc.dll","iconv-2.dll")}
        sha = digest(binary.encode())
        folder = root/"private/job/S1/G"
        self.assertEqual(driver.build.private_runtime(folder, runtime, sha, source=work), folder/binary)
        self.assertEqual({p.name for p in folder.iterdir()}, {binary,*runtime})
        for name in (binary,*runtime):
            file = folder/name
            file.write_bytes(b"drift")
            with self.assertRaisesRegex(ValueError, "changed pair runtime"):
                driver.build.private_runtime(folder, runtime, sha)
            file.write_bytes(name.encode())
        (folder/"other.dll").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "runtime files"):
            driver.build.private_runtime(folder, runtime, sha)

    def test_companion_command(self):
        row = self.link.fixture("strict","S1","half_float")
        link = row["link"]
        work = Win(row["image"]["path"]).parent
        command, helpers = driver.build.commands(work, Win(r"D:\src\tools\probes\win64_unwind"),
                                                  "S1", Win(row["command"][0]), Win(r"C:\llvm\clang.exe"))
        helper = str(work/"identity.obj")
        row.update(role="companion", command=command, helper_commands=helpers,
                   inputs=[row["inputs"][0], dict(path=helper)], log=dict(path=str(work/"build.log")))
        # Crystal resolves bcrypt.lib in --link-flags into an absolute library
        # at the end of the driver line. The sole intermediate is identity.obj.
        link.update(helpers=1)
        args = link["args"]
        at = args.index("/ENTRY:wmainCRTStartup") + 1
        args[at:at+2] = [helper]

        def read(value):
            return driver.build._recipe(value, "S1", "companion", self.link.stack)

        self.assertEqual(len(read(row)), 14)
        for field, key, value in (("link","helpers",0),
                                  ("link","args",args+["/OPT:ICF"]),
                                  ("link","args",args[:at]+["bcrypt.lib"]+args[at:]),
                                  ("link","linker",dict(link["linker"],sha256="0"*64))):
            changed = deepcopy(row)
            changed[field][key] = value
            with self.assertRaises(ValueError):
                read(changed)
        for cmd in (command, helpers[0]):
            cmd.append("-Ddebug")
            with self.assertRaisesRegex(ValueError, "pair command"):
                read(row)
            cmd.pop()

    def test_observer_text(self):
        section = SimpleNamespace(name=".text", rva=4096, size=2, data=b"ab\0", flags=0x60000020)
        image = SimpleNamespace(sections={1:section}, read=lambda rva,n,code: section.data[:n])
        self.assertEqual(driver._text(image), digest(b"ab"))
        section.data = b"ab!"
        with self.assertRaisesRegex(ValueError, "padding"):
            driver._text(image)
        section.data = b"ab"
        image.sections[2] = section
        with self.assertRaisesRegex(ValueError, "section set"):
            driver._text(image)

    def test_reviewed_layout_and_isolation(self):
        profile = self.link.version
        pins = self.link.pins
        keys = ("h0-p/S1/H0", "h0-p/S1/P")
        assignment = dict(profile=profile, builds={key:dict(source=driver.pair_sources.TREES[key.split("/")[-1]])
                                                   for key in keys})

        def artifact(side, role):
            return dict(cache=f"D:/work/{side}/{role}/cache/source", source_root=f"D:/tree/h0-p/{side}",
                        image=digest((side+role).encode()), libraries=self.link.imports)

        proofs = {}
        for key in keys:
            side = key.split("/")[-1]
            proofs[key] = dict(side=side, experiment="h0-p", mode="S1", source=assignment["builds"][key]["source"],
                               ordinary=artifact(side,"ordinary"), companion=artifact(side,"companion"),
                               observer=dict(fingerprint=digest(key.encode()), text=digest(side.encode())))

        def check():
            return driver._validate_builds(assignment, proofs, pins, self.link.imports)

        self.assertEqual(check(), list(keys))
        with self.assertRaisesRegex(ValueError,"strict controls"):
            driver._validate_builds(assignment, proofs, pins, {})
        pins["profiles"][profile]["prerequisite_observers"] = {
            k:v["observer"]["fingerprint"] for k,v in proofs.items()}
        self.assertEqual(check(), list(keys))
        pins["profiles"][profile]["prerequisite_text"] = {k:v["observer"]["text"] for k,v in proofs.items()}
        self.assertEqual(check(), [])
        proofs[keys[0]]["observer"]["text"] = "f"*64
        self.assertEqual(check(), [keys[0]])
        proofs[keys[0]]["observer"]["text"] = digest(b"H0")
        for field in ("cache","image"):
            item = proofs[keys[0]]["companion"]
            old = item[field]
            item[field] = proofs[keys[1]]["companion"][field]
            with self.assertRaisesRegex(ValueError, "reuse"):
                check()
            item[field] = old
        side = proofs[keys[1]]["ordinary"]
        root = side["source_root"]
        side["source_root"] = "D:/tree/p-g/P"
        with self.assertRaisesRegex(ValueError, "source workspace"):
            check()
        side["source_root"] = root
        proofs.pop(keys[0])
        with self.assertRaisesRegex(ValueError, "missing pair"):
            check()

    def test_wrong_conversion_or_status_order(self):
        observer = driver.observer

        def probe(name, raw, side, calls=()):
            data = bytes.fromhex(raw)
            relocs = {at:(4, SimpleNamespace(name=target)) for at,target in calls}
            sec = SimpleNamespace(data=data, frames={0:(len(data),)}, relocs=relocs)
            return observer._status(SimpleNamespace(name=name, offset=0, section=sec), side)

        load, store = "0fae11", "0fae19"
        for side, other, conversion in (("H0", "P", "c4e27913c0"), ("P", "H0", "62f27d0813c0")):
            good = load+store+conversion+store+"c3"
            self.assertEqual(probe(observer.WIDEN, good, side)["conversions"], [6])
            with self.assertRaisesRegex(ValueError, "conversion"):
                probe(observer.WIDEN, good, other)
            with self.assertRaisesRegex(ValueError, "conversion"):
                probe(observer.WIDEN, conversion+load+store+store+"c3", side)
        with self.assertRaisesRegex(ValueError, "outlined conversion"):
            probe(observer.WIDEN, load+store+store+"c3", "P")
        good = store+load+store+"e800000000"+store+load+"c3"
        self.assertEqual(probe(observer.REDUCE, good, "P", [(10,observer.INVOKE)])["writes"], [3,17])
        with self.assertRaisesRegex(ValueError, "reduction sample call"):
            probe(observer.REDUCE, good, "P", [(10,"*raise<String>:NoReturn")])
        with self.assertRaisesRegex(ValueError, "sample order"):
            probe(observer.REDUCE, good[6:], "P")

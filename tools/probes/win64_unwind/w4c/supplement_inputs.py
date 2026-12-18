"""Reviewed inputs for the bounded path and MXCSR diagnostics. No authority to launch."""
from functools import lru_cache
import gzip
import json
import lzma
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import controls
from inventory import decode, digest, encode, require
import path_plan
import path_sites
from w1a_binary import Image

PATH = Path(__file__).with_name("supplement.json.xz")
SHA = "ca8c3b0f5d62767525efc89bdbf33b4d2e71e1e38831fa3f8ea34ca88b8610d6"
CANDIDATES = "76ee7d21d19d36cfa1dc8a6ef2130de33da06927021cd8710c1a147857d92b78"
REVIEW = "e1fd897f5437a0a44b18ccdb73d7ddef4c4957cb067239ae5d38e228c1381593"


def _bound(archive, mode, sites, plan):
    """Rebind the frozen work events to both original H1 startup images."""
    with ZipFile(archive) as z, TemporaryDirectory() as folder:
        startup = decode(z.read("preflight.json"))["images"]["modes"][mode]
        raw = gzip.decompress(z.read(f"sealed/{mode}/startup.json.gz"))
        require(digest(raw)==startup["predictions"]["startup"],"unsealed H1 proof")
        proof = decode(raw)
        path = Path(folder)/"image.data"
        path.write_bytes(z.read(f"controls/layouts/startup/{mode}/probe.exe"))
        require(proof["mode"]==mode and proof["image"]==controls.sha(path),"H1 image identity")
        bound = path_plan.bind(sites,proof,Image(path))
    kernels = bound["kernels"]
    require(kernels.keys()==plan["kernels"].keys(),"changed diagnostic kernels")
    markers = {}
    for ordinal,row in bound["sites"].items():
        name = row["name"]
        expected = plan["sites"][str(ordinal)]
        require(expected["name"]==name,"changed diagnostic site")
        dest = {i:k for k,i in kernels[name]["delegates"].items()}
        require(expected.get("delegate")==dest.get(ordinal),"changed diagnostic edge")
        markers[str(ordinal)] = dict(name=name,phase=row["phase"],pc=row["pc"])
    require(markers.keys()==plan["sites"].keys(),"dropped diagnostic marker")
    return dict(mode=mode,kernels=kernels,sites=markers)


def export(gate_b, baseline, review, candidates):
    """Private export. No producer ZIP, live addresses, responses or runner files in the projection."""
    from path_rehearse import ARCHIVES

    require(controls.sha(candidates)==CANDIDATES,"changed commissioning candidates")
    reference = decode(candidates.read_bytes())
    with ZipFile(review) as z:
        raw = z.read("review.json")
    require(digest(raw)==REVIEW==reference["review"],"changed commissioning review")
    record = decode(raw)
    require(record["context"]==reference["context"] and record["differences"]==[]
            and not record["executed"] and not record["qualification_credit"]
            and not reference["execution_authorized"] and not reference["qualification_credit"]
            and reference["fixture"]==path_sites.SHA,"unexpected commissioning result")
    archives = []
    for lane,sha in ARCHIVES.items():
        path = baseline/f"w4-baseline-{lane}-1.zip"
        require(controls.sha(path)==sha,"changed H1 archive")
        archives.append(path)
    sites = path_plan.load(gate_b)
    plans = path_sites.manifest()
    bounds = {}
    for mode in controls.MODES:
        a,b = (_bound(archive,mode,sites,plans[mode]) for archive in archives)
        require(encode(a)==encode(b),"H1 marker disagreement")
        bounds[mode] = a
        for lane in ARCHIVES:
            checked = record["reviews"][lane]
            pair = reference["path_pairs"][mode]
            require(checked["matched_profile"] and checked["path_proofs"][mode]["mapping"]==pair["mapping"]
                    and checked["observer_images"]["plain/"+mode]==pair["plain"]
                    and checked["observer_images"]["companion/"+mode]==pair["marked"]
                    and checked["observer_images"]["status/"+mode]==reference["status_images"][mode],
                    "commissioning evidence mismatch")
    return lzma.compress(encode(dict(bounds=bounds,reference=reference,sites=path_plan.WORK_SITES)))


@lru_cache(maxsize=1)
def _checked(raw):
    require(digest(raw)==SHA,"changed diagnostic inputs")
    payload = lzma.decompress(raw)
    value = decode(payload)
    require(digest(encode(value["reference"]))==CANDIDATES and value["sites"]==path_plan.WORK_SITES
            and value["bounds"].keys()==set(controls.MODES),"diagnostic scope")
    return payload


def load():
    value = json.loads(_checked(PATH.read_bytes()))
    for bound in value["bounds"].values():
        bound["sites"] = {int(k):v for k,v in bound["sites"].items()}
    return value["reference"],value["bounds"]

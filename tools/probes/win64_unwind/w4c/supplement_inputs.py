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
SHA = "de92d68ca36ed936584f7e651d7ed274eb5e5363caaf8ea0931ac2e6c7b05f33"
CANDIDATES = "fcc2b1128933b0285f7b30ed66dc23f0a657888c4e329e9447eda2ba4f9294f5"
REVIEW = "adfd00f37a72fef1e725093f36ac7be43aa254e2d16b4eea7382ea4495edea23"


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

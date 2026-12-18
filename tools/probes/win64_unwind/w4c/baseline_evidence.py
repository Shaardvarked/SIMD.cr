"""Typed logical observations derived inside replay. Never accept a producer's comparison map."""
from collections import defaultdict
from inventory import digest, encode, require
import positions
from public_observer import select


def classification(row):
    """Separate payload availability from proof of execution of an internal path."""
    path, kind = row["key"][5:7]
    if kind == "synthetic" or path in ("legacy","object"):
        return "checked"
    if row["hosts"] == "per dispatch interval":
        require((kind,path) in (("public","matrix"),("validation","guard-start"),
                                ("validation","guard-end")), "unknown dispatch interval")
        return "interval"
    if kind == "witness" or (kind == "public" and path in ("dispatch","work")):
        return "witness"
    if (kind,path) == ("static","exclusions"):
        # The compact capture has no proof for all unexecuted edges.
        return "exclusions"
    if kind in ("numerical","direct_abi") or (kind,path) in (
            ("static","live"),("control","startup"),("control","preservation"),
            ("control","vdp"),("public","stderr"),("validation","slice"),
            ("control","calibrate-start"),("control","calibrate-end")):
        return "diagnostic"
    raise ValueError("unknown baseline evidence category")


def fingerprint(value):
    return digest(encode(value))


class Evidence:
    """Only consume callbacks after the responsible reader has graded the bytes."""

    def __init__(self, scopes, cpu):
        self.scopes = scopes
        self.cpu = cpu
        self.numerical = {}
        self.initial = defaultdict(dict)
        self.values = {}
        self.intervals = {}
        self.calibrations = {}
        self.sinks = {}
        self.statuses = {}

    def _put(self, uid, row, value):
        require(uid not in self.values, "duplicate baseline observation "+uid)
        self.values[uid] = fingerprint([row["expected"], value])

    def child(self, mode, child, result):
        uid = child["key"]
        if child["phase"] == 3:
            require(uid in ("plain","trace") and uid not in self.initial[mode],
                    "duplicate initialization")
            self.initial[mode][uid] = result["initialization"]
        else:
            row = self.scopes[mode][uid]
            require(row["key"][6] == "direct_abi" and result["sequences"] == row["count"]
                    and result["calls"] == row["count"] * row["coordinates"]["repetitions"]
                    and result["path_witness"] is False, "direct response count")
            self._put(uid, row, [result["calls"], result["observed"]])

    def public(self, mode, spec, result, content, table):
        kind = spec["kind"]
        if kind == "validation-list":
            groups = defaultdict(list)
            for line in content.splitlines()[:-1]:
                groups[line.split("\t",1)[0]].append(line)
            for uid in spec["expected"]:
                row = self.scopes[mode][uid]
                op, path = row["key"][4:6]
                require(path == "slice" and len(groups[op]) == row["count"], "Slice row ownership")
                self._put(uid,row,groups.pop(op))
            require(not groups, "unbound Slice rows")
            return
        uid, = spec["expected"]
        row = self.scopes[mode][uid]
        require(row["key"][5] == kind, "public process ownership")
        if kind.startswith("calibrate-"):
            value = [result["guard"],result["access"],result["fault"]-result["edge"]]
        elif kind == "stderr":
            value = result["stderr"]
            self.sinks[uid] = select(table,"FP16.add","Auto",44,result["live"])
        else:
            require(classification(row) == "interval" and uid not in self.intervals,
                    "unbound or duplicate interval")
            # Matrix payloads are fully checked point by point. Guards supply
            # only aggregate counts. Preserve this distinction even on agreement.
            self.intervals[uid] = dict(route=spec["expected"][uid], records=result["records"],
                                       output=digest(content.encode("ascii")))
            return
        self._put(uid,row,value)

    def finish(self, assignment, images, direct):
        assigned = {uid for part in assignment["modes"].values() for uid in part["assigned"]}
        expected, intervals = set(), set()
        statuses = 0
        for mode, scope in self.scopes.items():
            require(self.initial[mode].keys() == {"plain","trace"}, "missing initialization")
            for uid, row in scope.items():
                if uid not in assigned:
                    continue
                category = classification(row)
                if category == "interval":
                    intervals.add(uid)
                if category != "diagnostic":
                    continue
                expected.add(uid)
                path, kind = row["key"][5:7]
                if kind == "numerical" or path == "vdp":
                    state = self.numerical.pop(uid)
                    require(state["calls"] == row["count"] == state["flag_checks"],
                            "incomplete independent numerical status checks")
                    statuses += state["flag_checks"]
                    # Half-conversion output bits are comparable even when
                    # delegating the final eight changes the expected flags.
                    self.statuses[uid] = [state.pop("delegation"),state.pop("status")]
                    if path == "vdp":
                        require(state["held"] is True, "unscoped VDP calibration")
                        self.calibrations[uid] = dict(vendor=self.cpu["vendor"],
                            signature=self.cpu["signature"],hypothesis=state["hypothesis"])
                    self._put(uid,row,state)
                elif path == "startup":
                    self._put(uid,row,self.initial[mode])
                elif path == "preservation":
                    # This is one job-level shim control shared by the mode keys.
                    require(direct["sequences"] == row["count"], "standalone control count")
                    self._put(uid,row,{k:direct[k] for k in ("sequences","calls","echoes","aliases","status")})
                elif path == "live":
                    # The authenticated Gate B mapping also counts external
                    # dependencies. These are not H1 bodies or proof of exclusion.
                    coord = row["coordinates"]
                    require(coord.keys() == {"index","outside"} and coord["index"] == positions.INDEX
                            and type(coord["outside"]) is int and coord["outside"] >= 0,
                            "unexpected live mapping")
                    self._put(uid,row,[coord,images[mode]["positions"],self.initial[mode]])
        require(not self.numerical and expected == self.values.keys() and
                intervals == self.intervals.keys(), "incomplete diagnostic observations")
        return dict(values=self.values, intervals=self.intervals, vdp=self.calibrations,
                    sinks=self.sinks, statuses=self.statuses,
                    status_checks=statuses, qualification_credit=False)

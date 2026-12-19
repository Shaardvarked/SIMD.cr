"""Prospective entry workflow. A complete replay still requires independent review."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnostic
import entry_admission
import entry_campaign
import entry_compare
import inventory

ENTRY = diagnostic.Protocol("entry",entry_admission,entry_campaign,entry_compare,"pending_review")


def protocol(message):
    # Reuse the two named producer jobs and publication steps. The contracts,
    # parent-bound markers, result schemas and approval digests are disjoint.
    if "[w4-time]" in message.casefold():
        import timing_admission
        import timing_campaign
        return diagnostic.Protocol("entry",timing_admission,timing_campaign,timing_campaign,"pending_review")
    if "[w4-pilot]" in message.casefold():
        import pilot_admission
        import pilot_campaign
        import pilot_compare
        return diagnostic.Protocol("entry",pilot_admission,pilot_campaign,pilot_compare,"pending_review")
    return ENTRY


if __name__=="__main__":
    raise SystemExit(diagnostic.main(protocol(inventory.git("log","-1","--format=%B"))))

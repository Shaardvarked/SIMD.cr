"""Prospective entry workflow. A complete replay still requires independent review."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnostic
import entry_admission
import entry_campaign
import entry_compare

ENTRY = diagnostic.Protocol("entry",entry_admission,entry_campaign,entry_compare,"pending_review")


if __name__=="__main__":
    raise SystemExit(diagnostic.main(ENTRY))

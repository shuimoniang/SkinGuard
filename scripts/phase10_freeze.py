"""Final immutable evidence ledger, including a private manifest without public case paths."""
import hashlib
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone
from phase10_transfer_roles import PUBLIC, PRIVATE, freeze, load
from phase7_common import filehash

BASE = "1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6"


def files():
    return sorted([*Path("scripts").glob("phase10*.py"),Path("scripts/verify_phase10_transfer.py"),
                   *Path("src/skinguard/phase10_transfer").glob("*.py"),
                   Path("tests/test_phase10_transfer.py"),*Path(".").glob("Skin*Implementation.md"),
                   *(p for p in PUBLIC.iterdir() if p.name!="FROZEN.json" and p.is_file())])


def audit(create):
    assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==BASE
    subprocess.run(["git","diff","--exit-code",BASE,"--"],check=True)
    assert load(PUBLIC/"FINAL_DECISION.json")["decision"]=="PROMISING_NOT_READY"
    assert load(PUBLIC/"BRIEF_AUDIT.json")["ranking_unchanged"]
    assert len(load(PUBLIC/"RANKING_SEAL.json")["arms"])==67
    assert "189 passed" in (PUBLIC/"regression.txt").read_text()
    assert (PUBLIC/"verification.txt").read_text().count("Independent verification passed")==2
    required = """BRANCH_AUDIT.md PROTOCOL_LOCK.json GATE_REPORT.json iterations.md BASELINE_REPRODUCTION.json
    ROLE_AUDIT.json REFERENCE_MANIFEST.json PREFLIGHT.json SIGNAL_DIAGNOSTICS.csv CALIBRATION_PARAMS.json
    RANKING_SEAL.json MAIN_COMPARISON.csv FOLD_COMPARISON.csv PAIRWISE.csv K_CURVES.csv COSTS.csv
    RETRIEVAL_ABLATIONS.csv STACK_COMPARISON.csv SKIN_GROUP_SUMMARY.csv ROUTING_COMPARISON.csv
    AGENT_REVIEW_PHASE10_TRANSFER.md FINAL_DECISION.json verification.txt regression.txt""".split()
    assert all((PUBLIC/name).stat().st_size for name in required)
    private = PRIVATE/"final_manifest.json"
    contents = {str(p.relative_to(PRIVATE)):filehash(p) for p in sorted(PRIVATE.rglob("*"))
                if p.is_file() and p!=private and p.name!="mutex"}
    if create:
        freeze(private,contents)
    assert load(private)==contents
    path = PUBLIC/"FROZEN.json"
    hashes = {str(p):filehash(p) for p in files()}
    if create:
        freeze(path,dict(base=BASE,closed=datetime.now(timezone.utc).isoformat(),files=hashes,
                         private_hash=filehash(private),private_count=len(contents)))
    record = load(path)
    assert record["files"]==hashes and record["private_hash"]==filehash(private)
    assert record["closed"]<load(PUBLIC/"PROTOCOL_LOCK.json")["deadline"]
    print("Verified",len(hashes),"public and source files,",len(contents),"private files, unchanged tracked tree")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    audit({"create":True,"verify":False}[sys.argv[1]])

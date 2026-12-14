"""No-label verification of the entire core ledger before unblinding."""
from collections import Counter
import sys
from datetime import datetime
import numpy as np
from phase7_common import filehash
from phase10_transfer_roles import PRIVATE, PUBLIC, load, fp, freeze
from phase10_transfer_gpu import LOG, ARMS, score
from phase10_transfer_evaluate import table
from skinguard.phase10_transfer.prompts import request


def audit(stages):
    lock = load(PUBLIC/"PROTOCOL_LOCK.json")
    assert all(filehash(k)==v for k,v in lock["code"].items())
    assert filehash(PUBLIC/"REFERENCE_MANIFEST.json")==lock["manifest"]
    identity = load(PRIVATE/"identity.json")
    index = load(PRIVATE/"image_index.json")
    manifest = load(PUBLIC/"REFERENCE_MANIFEST.json")
    assert fp(identity)==manifest["identity"] and fp(index)==manifest["image_hash"]
    assert len(index)==1512
    for s,row in index.items():
        for tag in ("target","ref"):
            assert filehash(PRIVATE/"images"/f"{s}-{tag}.jpg")==row[tag]
    summary,diagnostics = [],[]
    ledger = {}
    for stage in stages:
        for f in range(4):
            directory = PRIVATE/str(f)
            roles,meta,refs = [load(directory/(k+".json")) for k in ("roles","metadata","retrieval")]
            fold = manifest["folds"][f]
            assert fp(roles)==fold["roles"] and fp(refs)==fold["retrieval"]
            assert filehash(directory/"metadata.json")==fold["metadata"]
            slots = sorted(roles[stage+"_scores"])
            stats = {a:[] for a in ARMS}
            for s in slots:
                for a in ARMS:
                    path = LOG/f"{stage}-{f}-{s}-{a}.json"
                    r = load(path)
                    assert (r["fold"],r["slot"],r["arm"])==(f,s,a)
                    assert r["key"]==fp([fp(lock),f,s,a,r["prompts"],r["images"]])
                    assert r["key"] not in ledger
                    ledger[r["key"]] = filehash(path)
                    starts = sorted(LOG.glob(path.stem+".*.started"))
                    assert 1<=len(starts)<=3 and all(load(p)["key"]==r["key"] for p in starts)
                    assert load(starts[-1])["at"]<=r["at"]<lock["stop"]
                    for swap in (0,1):
                        texts,images = request(f,roles,identity,meta,s,refs[s],a,swap)
                        prompt = r["prompts"][swap]
                        assert prompt.count("<|image_pad|>")==len(images)
                        fragments = prompt.split("<|vision_start|><|image_pad|><|vision_end|>")
                        assert len(fragments)==len(texts) and all(t in p for t,p in zip(texts,fragments))
                        assert len(r["grid"])==2*len(images)
                        from PIL import Image
                        for i,(sid,kind) in enumerate(images):
                            tag = "ref" if kind=="gray" else kind
                            with Image.open(PRIVATE/"images"/f"{sid}-{tag}.jpg") as im:
                                assert fp([kind,index[sid][tag],im.size])==r["images"][i]
                    assert score(*r["logits"])==r["score"]
                    stats[a].append(r)
                real = stats["R1"][-1]
                assert real["images"]==stats["R4"][-1]["images"]
                assert real["prompts"]==stats["R3"][-1]["prompts"]
                assert real["grid"]==stats["R3"][-1]["grid"]
                assert real["images"][:-1]!=stats["R3"][-1]["images"][:-1]
                assert real["prompts"]!=stats["R4"][-1]["prompts"]
                assert len({v[-1]["images"][-1] for v in stats.values()})==1
            for a,records in stats.items():
                sides = [(b-c,e-d) for (b,c),(d,e) in (r["logits"] for r in records)]
                levels = Counter(r["score"] for r in records)
                summary.append(dict(stage=stage,fold=f,arm=a,logical=len(slots),references=0 if a=="Z0" else len(slots)*4,
                    successful_forwards=2*len(records),tokens=sum(sum(r["tokens"]) for r in records),
                    forward_wall_s=sum(r["seconds"] for r in records),peak_bytes=max(max(r["peak"]) for r in records)))
                diagnostics.append(dict(stage=stage,fold=f,arm=a,n=len(records),levels=len(levels),
                    largest=max(levels.values()),ab_corr=np.corrcoef(np.array(sides).T)[0,1],
                    changed_vs_R1=sum(x["score"]!=y["score"] for x,y in zip(records,stats["R1"])),
                    median_abs_delta=np.median([abs(x["score"]-y["score"]) for x,y in zip(records,stats["R1"])])))
    costs = []
    workers = sorted(LOG.glob("*.worker"))
    for worker in workers:
        info,end = load(worker),load(worker.with_suffix(".end"))
        elapsed = (datetime.fromisoformat(end["at"])-datetime.fromisoformat(info["at"])).total_seconds()
        costs.append(dict(stage=info["stage"],start=info["at"],end=end["at"],wall_s=elapsed,
                          gpu_seconds=end["gpu_seconds"],cumulative_forwards=end["count"]))
    starts = list(LOG.glob("*.started"))
    count = sum(load(p)["count"] for p in starts)
    gpu = sum(r["gpu_seconds"] for r in costs)
    assert count==costs[-1]["cumulative_forwards"]<=16000 and gpu<=32*3600
    expected = 384+2*len(ledger)
    assert count>=expected
    tag = stages[-1]
    freeze(PRIVATE/f"{tag}_ledger.json",ledger)
    freeze(PUBLIC/f"{tag.upper()}_AUDIT.json",dict(ledger=fp(ledger),unique_requests=len(ledger),
           started=count,extra_forwards=count-expected,gpu_seconds=gpu,workers=costs))
    if tag=="held":
        table("SIGNAL_DIAGNOSTICS",diagnostics)
        table("COSTS",summary)
        table("WORKER_COSTS",costs)
    print(tag,len(ledger),count,gpu)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    audit({"cal":["cal"],"held":["cal","held"]}[sys.argv[1]])

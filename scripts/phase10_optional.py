"""Pre-unblinding secondary controls, append-only and isolated from primary scores."""
import fcntl
import sys
import numpy as np
import phase10_transfer_gpu as gpu
from phase10_transfer_roles import load, fp, freeze, PRIVATE, PUBLIC
from phase7_common import filehash, order
from skinguard.phase10_transfer.prompts import annotation, request, score
from skinguard.phase10_transfer.retrieval import validate

EXTRA = ("R5","R6","R7")


def optional_request(fold, roles, identity, metadata, query, row, arm, swap, reverse=False):
    if arm not in EXTRA or reverse:
        raise ValueError("Wrong supplemental arm")
    texts, images = request(fold,roles,identity,metadata,query,row,"R1",swap)
    if arm=="R5":
        validate(fold,roles,identity,query,row["top"])
        for i,s in enumerate(row["top"]):
            texts[i] = annotation(metadata[s],roles["library"][s],row["similarities"][s],i+1)
            images[i] = (s,"ref")
    elif arm=="R6":
        texts = ["\n".join(texts[:-1]),texts[-1]]
        images = images[-1:]
    else:
        for i,s in enumerate(row["R1"]):
            label = ("BENIGN","MALIGNANT")[roles["library"][s]]
            texts[i] = f"Reference {i+1}. Dataset label: {label}."
    return texts, images


def register():
    assert load(PUBLIC/"RANKING_SEAL.json")["primary"]=="T05"
    assert load(PUBLIC/"HELD_AUDIT.json")["started"]+5676+12<=16000
    freeze(PUBLIC/"OPTIONAL_LOCK.json",dict(core=filehash(PUBLIC/"RANKING_SEAL.json"),
           code=filehash(__file__),signals=list(EXTRA),features="S04 probability plus signal",
           C=1,standardize=True,primary="T05",additional_forwards=5676))


def infer(stage):
    if (PUBLIC/"MAIN_COMPARISON.csv").exists():
        raise RuntimeError("Outcomes already opened")
    register()
    if stage=="held":
        assert load(PUBLIC/"OPTIONAL_FIT.json")["complete"]
    with (gpu.LOG/"mutex").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = gpu.ARMS,gpu.request
        try:
            gpu.ARMS,gpu.request = EXTRA,optional_request
            gpu.run(stage)
        finally:
            gpu.ARMS,gpu.request = original


def process(stage):
    from scipy.special import expit
    from skinguard.phase10_transfer.fusion import fit, apply
    register()
    hashes = []
    heads = {}
    costs = []
    identity = load(PRIVATE/"identity.json")
    for f in range(4):
        folder = PRIVATE/str(f)
        roles,refs,meta = [load(folder/(k+".json")) for k in ("roles","retrieval","metadata")]
        slots = sorted(roles[stage+"_scores"])
        pack = dict(scores={},probs={},queues={})
        heads[str(f)] = {}
        for arm in EXTRA:
            features = []
            tokens = seconds = peak = 0
            for s in slots:
                path = gpu.LOG/f"{stage}-{f}-{s}-{arm}.json"
                r = load(path)
                assert (f,s,arm)==(r["fold"],r["slot"],r["arm"])
                assert r["key"]==fp([fp(load(PUBLIC/"PROTOCOL_LOCK.json")),f,s,arm,r["prompts"],r["images"]])
                assert load(path.with_suffix(".0.started"))["key"]==r["key"]
                assert r["score"]==score(*r["logits"])
                for swap in (0,1):
                    texts,images = optional_request(f,roles,identity,meta,s,refs[s],arm,swap)
                    assert all(t in r["prompts"][swap] for t in texts)
                    assert len(r["grid"])==2*len(images)
                assert r["images"][-1]==load(gpu.LOG/f"{stage}-{f}-{s}-R1.json")["images"][-1]
                features.append([roles[stage+"_scores"][s]["S04"],r["score"]])
                tokens += sum(r["tokens"])
                seconds += r["seconds"]
                peak = max(peak,*r["peak"])
            costs.append(dict(arm=arm,fold=f,logical=len(slots),tokens=tokens,seconds=seconds,peak=peak))
            if stage=="cal":
                heads[str(f)][arm] = fit(features,[roles["cal_y"][s] for s in slots])
            else:
                head = load(PUBLIC/"OPTIONAL_FIT.json")["heads"][str(f)][arm]
                z = apply(head,features)
                assert np.isfinite(z).all()
                pack["scores"][arm] = dict(zip(slots,z.tolist()))
                pack["probs"][arm] = dict(zip(slots,expit(z).tolist()))
                pack["queues"][arm] = order(pack["scores"][arm])
        if stage=="held":
            freeze(folder/"optional_rank.json",pack)
            hashes.append(fp(pack))
    if stage=="cal":
        freeze(PUBLIC/"OPTIONAL_FIT.json",dict(complete=True,heads=heads,costs=costs))
    else:
        freeze(PUBLIC/"OPTIONAL_SEAL.json",dict(hashes=hashes,costs=costs,
              core=filehash(PUBLIC/"RANKING_SEAL.json"),fit=filehash(PUBLIC/"OPTIONAL_FIT.json")))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    action = sys.argv[1]
    if action=="register":
        register()
    elif action in ("cal","held"):
        infer(action)
    elif action in ("fit","seal"):
        process("cal" if action=="fit" else "held")
    else:
        raise ValueError(action)

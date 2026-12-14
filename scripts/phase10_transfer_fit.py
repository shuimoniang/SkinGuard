"""Train only on the preselected calibration slots. No held outcomes."""
import numpy as np
from phase10_transfer_gpu import LOG, ARMS, fp, score, PUBLIC, PRIVATE, load, freeze
from phase10_transfer_tone import offset
from skinguard.phase10_transfer.fusion import fit, design, RECIPES
from phase7_common import filehash


def features(f, part):
    folder = PRIVATE/str(f)
    roles = load(folder/"roles.json")
    refs = load(folder/"retrieval.json")
    stack = load(folder/"stack.json")
    assert fp(stack)==load(PUBLIC/"STACK_FIT.json")[str(f)]["scores"]
    manifest = load(PUBLIC/"REFERENCE_MANIFEST.json")["folds"][f]
    assert fp(roles)==manifest["roles"] and fp(refs)==manifest["retrieval"]
    lock = fp(load(PUBLIC/"PROTOCOL_LOCK.json"))
    rows = {}
    for s,b in roles[part+"_scores"].items():
        row = dict(b,M00=stack[part][s],K0=refs[s]["K0"],K1=refs[s]["K1"])
        for arm in ARMS:
            r = load(LOG/f"{part}-{f}-{s}-{arm}.json")
            assert (r["arm"],r["fold"],r["slot"])==(arm,f,s)
            assert r["key"]==fp([lock,f,s,arm,r["prompts"],r["images"]])
            assert r["score"]==score(*r["logits"])
            row[arm] = r["score"]
        rows[s] = row
    return rows


def train():
    assert load(PUBLIC/"PREFLIGHT.json")["passed"]
    priors = load(PUBLIC/"FAIRCAL_PRIOR.json")["folds"]
    folds = {}
    for f in range(4):
        folder = PRIVATE/str(f)
        rows = features(f,"cal")
        freeze(folder/"cal_features.json",rows)
        y = load(folder/"roles.json")["cal_y"]
        assert rows.keys()==y.keys()
        keys = sorted(rows)
        heads = {a:fit(design(rows,keys,fields),[y[s] for s in keys]) for a,fields in RECIPES.items()}
        pred = load(folder/"tone.json")
        prior = priors[str(f)]
        assert fp(pred)==prior["predictions"]
        rag = offset({s:rows[s]["R1"] for s in keys if not y[s]},pred)
        shifts = {}
        for g,r in rag.items():
            num = prior["probability"][g]
            active = num["status"]=="SUPPORTED" and r["status"]=="SUPPORTED"
            shifts[g] = {}
            for a in ("T01","T05"):
                beta = np.array(heads[a]["coef"])/heads[a]["scale"]
                d = beta[0]*num["delta"]
                if a=="T05":
                    d = d+beta[1]*r["delta"]*r["n"]/(r["n"]+20) if active else 0.
                shifts[g][a] = float(d)
        q = float(np.quantile([abs(row["S04"]-.5) for row in rows.values()],.3))
        folds[str(f)] = dict(heads=heads,source=fp(rows),labels=fp(y),rag=rag,shifts=shifts,q30=q,
                              visual="NEGATIVE_VISUAL_WEIGHT" if heads["T05"]["coef"][1]<0 else "NONNEGATIVE")
    freeze(PUBLIC/"CALIBRATION_PARAMS.json",dict(complete=True,folds=folds,recipes=RECIPES,
           implementation=filehash(__file__)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    train()

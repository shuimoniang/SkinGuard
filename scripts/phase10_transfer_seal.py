"""Outcome-free locked inference and queue sealing."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from phase7_common import order, filehash, K, N
from phase9_core import now
from phase10_transfer_roles import PRIVATE, PUBLIC, OLD, load, freeze, fp
from phase10_transfer_fit import features
from phase10_transfer_route import prepare
from skinguard.phase10_transfer.fusion import fit, apply, design, RECIPES
from skinguard.phase10_transfer.routing import replay

TTA = {f"M01_{a}":["M01",a] for a in ("R1","Z0","K1")}


def attach(f, rows):
    scores = load(PRIVATE/str(f)/"tta.json")
    assert fp(scores)==load(PUBLIC/"TTA_FIT.json")["folds"][str(f)]["scores"]
    for s,row in rows.items():
        row["M01"] = scores[s]


def lock_inputs():
    prepare()
    tta = {}
    for f in range(4):
        folder = PRIVATE/str(f)
        rows = load(folder/"cal_features.json")
        labels = load(folder/"roles.json")["cal_y"]
        attach(f,rows)
        keys = sorted(rows)
        tta[str(f)] = {a:fit(design(rows,keys,fields),[labels[s] for s in keys]) for a,fields in TTA.items()}
    files = [*Path("scripts").glob("phase10_transfer*.py"),
             *Path("src/skinguard/phase10_transfer").glob("*.py"),
             *(PUBLIC/p for p in ("PROTOCOL_LOCK.json","CALIBRATION_PARAMS.json","FAIRCAL_PRIOR.json",
                                  "STACK_FIT.json","TTA_LOCK.json","TTA_FIT.json","ROUTING_LOCK.json",
                                  "PREFLIGHT.json","REFERENCE_MANIFEST.json","ROLE_AUDIT.json"))]
    freeze(PUBLIC/"INFERENCE_LOCK.json",dict(files={str(p):filehash(p) for p in files},
           tta=tta,recipes=RECIPES|TTA,primary="T05",K=K,N=N,
           routing="q30 S04 uncertainty only, use sigmoid of C fits T01/T05",
           unsupported=["56 independent offsets"],bootstrap=2200))


def rank(f,lock):
    folder = PRIVATE/str(f)
    rows = features(f,"held")
    attach(f,rows)
    freeze(folder/"held_features.json",rows)
    keys = sorted(rows)
    assert len(keys)==N[f]
    old = load(OLD/f"full{f}.json")
    assert fp(old)==load("phase9/Final_rescue/P9_SELECTION_LOCK.json")["all_queues"][f]
    scores = old["scores"].copy()
    probs = {a:scores[a] for a in ("V01","V02_S06")}
    for a in ("V04","V05","V06","V07","V05_wrong","V05_noV"):
        probs[a] = {s:float(expit(v)) for s,v in scores[a].items()}
    assert all(scores["V01"][s]==rows[s]["S04"] and scores["V02_S06"][s]==rows[s]["S06"] for s in keys)
    params = load(PUBLIC/"CALIBRATION_PARAMS.json")["folds"][str(f)]
    heads = params["heads"]|lock["tta"][str(f)]
    for a,fields in lock["recipes"].items():
        x = design(rows,keys,fields)
        logits = apply(heads[a],x)
        scores[a] = dict(zip(keys,(x[:,0] if a in ("T02","T03") else logits).tolist()))
        probs[a] = dict(zip(keys,expit(logits).tolist()))
    for a in ("M00","M01"):
        scores[a] = probs[a] = {s:rows[s][a] for s in keys}
    pred = load(folder/"tone.json")
    prior = load(PUBLIC/"FAIRCAL_PRIOR.json")["folds"][str(f)]
    assert fp(pred)==prior["predictions"]
    for a in ("T01","T05","V01"):
        adjusted = {}
        for s in keys:
            g = pred[s]["group"]
            if a=="V01":
                v = logit(np.clip(scores[a][s],1e-6,1-1e-6))-prior["logit"][g]["delta"]
            else:
                v = scores[a][s]-params["shifts"][g][a]
            adjusted[s] = float(v)
        scores[a+"_FairCal"] = adjusted
        probs[a+"_FairCal"] = {s:float(expit(v)) for s,v in adjusted.items()}
    routes = load(folder/"routes.json")
    assert fp(routes)==load(PUBLIC/"ROUTING_LOCK.json")["folds"][f]["hash"]
    for a,mask in routes.items():
        scores[a] = probs[a] = replay(probs["T01"],mask,probs["T05"].__getitem__)
    queues = {}
    for a,values in scores.items():
        assert values.keys()==rows.keys() and np.isfinite(list(values.values())).all()
        queues[a] = order(values)
        if a in old["queues"]:
            assert queues[a]==old["queues"][a]
    pack = dict(scores=scores,probs=probs,queues=queues,features=fp(rows))
    freeze(folder/"rank.json",pack)
    return fp(pack), sorted(scores)


def seal():
    lock = load(PUBLIC/"INFERENCE_LOCK.json")
    assert all(filehash(p)==h for p,h in lock["files"].items())
    result = [rank(f,lock) for f in range(4)]
    assert all(arms==result[0][1] for _,arms in result)
    path = PUBLIC/"RANKING_SEAL.json"
    freeze(path,dict(lock=fp(lock),hashes=[h for h,_ in result],arms=result[0][1],
                     sealed=load(path)["sealed"] if path.exists() else now(),primary="T05",K=K))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    {"lock":lock_inputs,"seal":seal}[sys.argv[1]]()

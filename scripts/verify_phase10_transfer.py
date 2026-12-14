"""Independent post-seal checks. Does not train or generate predictions on demand."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import expit

PUB = Path("phase10_dmy_transfer")
PRIV = Path(".runtime/phase10_dmy_transfer")


def read(path):
    return json.loads(path.read_text())


def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def csvrows(name):
    with (PUB/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def check_rank(z, queue):
    ordered = sorted(z,key=lambda s:(-z[s],digest([20261213,s])))
    assert ordered==queue


def check_heads(f, pack, spec):
    folder = PRIV/str(f)
    rows = read(folder/"held_features.json")
    assert digest(rows)==pack["features"]
    params = read(PUB/"CALIBRATION_PARAMS.json")["folds"][str(f)]
    heads = params["heads"] | spec["tta"][str(f)]
    for s,row in rows.items():
        for signal in ("R1","R2","R3","R4","Z0"):
            raw = read(PRIV/"receipts"/f"held-{f}-{s}-{signal}.json")
            (a,b),(c,d) = raw["logits"]
            assert (a-b+d-c)/2==row[signal]
        for arm,fields in spec["recipes"].items():
            x = [v for k in fields for v in (row[k] if isinstance(row[k],list) else [row[k]])]
            head = heads[arm]
            beta = np.array(head["coef"])/head["scale"]
            score = head["intercept"]+sum((v-m)*w for v,m,w in zip(x,head["mean"],beta,strict=True))
            expected = x[0] if arm in ("T02","T03") else score
            assert abs(expected-pack["scores"][arm][s])<1e-10
            assert abs(expit(score)-pack["probs"][arm][s])<1e-10


def ap_auc(z, y, weights):
    positive = np.zeros(len(weights))
    negative = np.zeros(len(weights))
    numerator = np.zeros(len(weights))
    pairs = np.zeros(len(weights))
    for value in sorted(set(z),reverse=True):
        tied = z==value
        pos = weights[:,tied & y].sum(axis=1)
        neg = weights[:,tied & ~y].sum(axis=1)
        pairs += neg*(positive+pos*.5)
        positive += pos
        negative += neg
        numerator += pos*positive/np.maximum(positive+negative,1)
    with np.errstate(invalid="ignore"):
        return np.array([numerator/positive,pairs/(positive*negative)])


def verify():
    lock = read(PUB/"RANKING_SEAL.json")
    spec = read(PUB/"INFERENCE_LOCK.json")
    assert digest(spec)==lock["lock"] and lock["primary"]=="T05"
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in spec["files"].items())
    packs = [read(PRIV/str(f)/"rank.json") for f in range(4)]
    assert [digest(p) for p in packs]==lock["hashes"]
    budgets = [29,30,32,26]
    for f,p in enumerate(packs):
        assert sorted(p["scores"])==lock["arms"]
        for arm,z in p["scores"].items():
            check_rank(z,p["queues"][arm])
        check_heads(f,p,spec)
    pairs = csvrows("PAIRWISE")
    contrast = {r[k] for r in pairs for k in ("arm","ref")}
    truth = {digest(["phase7",r["id"]])[:16]:r for path in (PRIV.parent/"phase6_p0/data/truth").glob("*.json")
             for r in read(path)}
    assert len(truth)==1512 and sum(r["y"] for r in truth.values())==666
    sizes = [148,150,160,132]
    rng = np.random.default_rng(20261213)
    weights,labels,ids = [],[],[]
    for f,p in enumerate(packs):
        keys = sorted(p["scores"]["V01"])
        assert len(keys)==sizes[f]
        groups = sorted({truth[s]["cluster"] for s in keys})
        n = len(groups)
        draws = rng.multinomial(n,[1/n]*n,size=2200)
        weights.append(
                       np.vstack([np.ones(len(keys),dtype=int),draws[:,[groups.index(truth[s]["cluster"]) for s in keys]]]))
        labels.append(np.array([truth[s]["y"] for s in keys],dtype=bool))
        ids.append(keys)
    assert [sum(y) for y in labels]==[19,18,24,20] and len(set().union(*ids))==590
    denominator = sum(w[:,y].sum(axis=1) for w,y in zip(weights,labels))
    assert denominator[0]==81
    results = {}
    main = {r["arm"]:r for r in csvrows("MAIN_COMPARISON")}
    folds = {(r["arm"],int(r["fold"])):r for r in csvrows("FOLD_COMPARISON")}
    assert sorted(main)==lock["arms"]
    for arm in main:
        metrics = []
        hit = np.zeros(2201)
        for f,(keys,w,y,p) in enumerate(zip(ids,weights,labels,packs)):
            mask = np.isin(keys,p["queues"][arm][:budgets[f]])
            assert mask.sum()==budgets[f]
            h = w[:,y&mask].sum(axis=1)
            assert h[0]==int(folds[arm,f]["hits"])
            hit += h
            z = np.asarray([p["scores"][arm][s] for s in keys])
            m = ap_auc(z,y,w if arm in contrast else w[:1])
            metrics.append(m)
            for name,value in zip(("ap","auc"),m[:,0]):
                assert abs(float(folds[arm,f][name])-value)<1e-10
        assert hit[0]==int(main[arm]["hits"])
        m = np.average(metrics,axis=0,weights=sizes)
        for name,value in zip(("ap","auc"),m[:,0]):
            assert abs(float(main[arm][name])-value)<1e-10
        if arm in contrast:
            results[arm] = np.vstack((hit/denominator*100,m))
    for row in pairs:
        delta = results[row["arm"]]-results[row["ref"]]
        for metric,v in zip(("capture","ap","auc"),delta):
            for suffix,value in zip(("delta","low","high"),[v[0],*np.nanpercentile(v[1:],[2.5,97.5])]):
                assert math.isclose(value,float(row[metric+"_"+suffix]),abs_tol=1e-9)
    for row in csvrows("K_CURVES"):
        hits = sum(truth[s]["y"] for f,p in enumerate(packs)
                   for s in p["queues"][row["arm"]][:sizes[f]*int(row["percent"])//100])
        assert hits==int(row["hits"])
    print("Independent verification passed",len(main),"arms",len(pairs),"paired contrasts, 2200 draws")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify()

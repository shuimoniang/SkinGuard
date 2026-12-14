"""Read-only outcome boundary. Never import training, retrieval or inference."""
from collections import Counter
import csv
import io
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from phase7_common import K, N, SEED, order, filehash
from phase10_transfer_roles import PRIVATE, PUBLIC, freeze, load, fp, slot
from skinguard.phase10_transfer.statistics import draw_weights, paired_delta

PAIRS = [("T05",b) for b in ("T04","V01","V00","V04","V05","T01","T06","T07","T08","T09a","T09b")]
PAIRS += [("T03","T02"),("M02","M03"),("M01_R1","M01_Z0"),("T10a","T10b")]
PAIRS += [(a+"_FairCal",a) for a in ("T01","T05","V01")]
PAIRS += [(a,"T05") for a in ("U30","U30_cap","Boundary","Random")]
ROUTES = ["U30","U30_cap","Boundary","Random"]


def table(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = PUBLIC/(name+".csv")
    if path.exists():
        if path.read_text()!=stream.getvalue():
            raise ValueError("Reproduction mismatch "+name)
    else:
        with path.open("x") as out:
            out.write(stream.getvalue())


def sealed():
    seal = load(PUBLIC/"RANKING_SEAL.json")
    lock = load(PUBLIC/"INFERENCE_LOCK.json")
    assert seal["primary"]==lock["primary"]=="T05" and seal["K"]==K
    assert fp(lock)==seal["lock"] and all(filehash(p)==h for p,h in lock["files"].items())
    packs = [load(PRIVATE/str(f)/"rank.json") for f in range(4)]
    assert list(map(fp,packs))==seal["hashes"]
    for f,p in enumerate(packs):
        assert sorted(p["scores"])==sorted(p["queues"])==seal["arms"]
        assert len(p["scores"]["T05"])==N[f]
        for a,x in p["scores"].items():
            assert x.keys()==p["scores"]["V01"].keys() and order(x)==p["queues"][a]
            assert np.isfinite(list(x.values())).all()
            if a in p["probs"]:
                assert p["probs"][a].keys()==x.keys() and all(0<=v<=1 for v in p["probs"][a].values())
    return packs


def evaluate():
    packs = sealed()
    from phase7_roles import cohort
    truth = {slot(c):r for c,r in cohort().items()}
    mal = {s for s,r in truth.items() if r["y"]}
    keys = [sorted(p["scores"]["V01"]) for p in packs]
    neg = set().union(*keys)
    assert len(truth)==1512 and len({r["cluster"] for r in truth.values()})==904
    assert len(mal)==666 and len(neg)==590 and len(neg&mal)==81
    assert [len(set(ids)&mal) for ids in keys]==[19,18,24,20]
    y = [np.array([int(s in mal) for s in ids]) for ids in keys]
    rng = np.random.default_rng(SEED)
    w = [draw_weights([truth[s]["cluster"] for s in ids],rng) for ids in keys]
    arms = sorted(packs[0]["scores"])
    relevant = set().union(*PAIRS)
    scores,selected,queues = {},{},{}
    folds,curves,summary,groups,pairs,confusion = [],[],[],[],[],[]
    changes = {}
    routes = [load(PRIVATE/str(f)/"routes.json") for f in range(4)]
    pred = {}
    for f,ids in enumerate(keys):
        tone = load(PRIVATE/str(f)/"tone.json")
        assert fp(tone)==load(PUBLIC/"FAIRCAL_PRIOR.json")["folds"][str(f)]["predictions"]
        assert fp(routes[f])==load(PUBLIC/"ROUTING_LOCK.json")["folds"][f]["hash"]
        pred.update({s:tone[s]["group"] for s in ids})
        counts = Counter((truth[s]["group"],pred[s]) for s in ids)
        confusion.extend(dict(fold=f,observed=g,estimated=h,n=n) for (g,h),n in sorted(counts.items()))
    for a in arms:
        part = []
        q = set()
        scores[a], selected[a] = [],[]
        for f,(p,ids,t,k) in enumerate(zip(packs,keys,y,K)):
            vals = p["scores"][a]
            z = np.array([vals[s] for s in ids])
            ranking = p["queues"][a]
            review = set(ranking[:k])
            q.update(review)
            mask = np.array([s in review for s in ids])
            selected[a].append(mask)
            scores[a].append(z)
            cut = vals[ranking[k-1]]
            ties = sum(vals[s]==cut for s in review) if cut==vals[ranking[k]] else 0
            brier = loss = None
            if a in p["probs"]:
                prob = np.array([p["probs"][a][s] for s in ids])
                brier = float(np.mean((t-prob)**2))
                loss = float(log_loss(t,prob))
            hits = len(review&mal)
            part.append(dict(arm=a,fold=f,n=len(ids),fn=int(sum(t)),k=k,hits=hits,
                capture=hits/sum(t),precision=hits/k,residual=sum(t)-hits,
                ap=average_precision_score(t,z),auc=roc_auc_score(t,z),brier=brier,logloss=loss,
                levels=len(set(z)),largest=max(Counter(z).values()),ties=ties,
                stable=len(review&set(order(vals,SEED+1)[:k])),changed_vs_S04=len(review-set(p["queues"]["V01"][:k]))))
        assert len(q)==117
        folds.extend(part)
        queues[a]=q
        h = len(q&mal)
        summary.append(dict(arm=a,n=590,fn=81,k=117,hits=h,capture=h/81,precision=h/117,
            residual=81-h,coverage=(585+h)/666,
            **{m:np.average([r[m] for r in part],weights=N) if part[0][m] is not None else None
               for m in ("ap","auc","brier","logloss")},
            ties=sum(r["ties"] for r in part),stable=sum(r["stable"] for r in part),
            changed_vs_S04=sum(r["changed_vs_S04"] for r in part)))
        for pct in (10,15,20,25,30):
            picked = set().union(*(p["queues"][a][:n*pct//100] for p,n in zip(packs,N)))
            curves.append(dict(arm=a,percent=pct,k=len(picked),hits=len(picked&mal),capture=len(picked&mal)/81))
        for g in sorted({r["group"] for r in truth.values()}):
            pool = {s for s,r in truth.items() if r["group"]==g}
            fn = pool&neg&mal
            groups.append(dict(arm=a,group=g,n=len(pool),malignant=len(pool&mal),negative=len(pool&neg),
                fn=len(fn),hits=len(fn&q),reviewed=len(pool&q),residual=len(fn-q),
                capture=len(fn&q)/len(fn) if len(fn)>=5 else None,
                support="DESCRIPTIVE" if len(fn)>=5 else "NOT_SUPPORTED"))
    draws = paired_delta(y,w,selected,{a:scores[a] for a in sorted(relevant)},N)
    by = {r["arm"]:r for r in summary}
    for a,b in PAIRS:
        left,right = queues[a],queues[b]
        plus,minus = (left-right)&mal,(right-left)&mal
        changes[a+"-"+b] = dict(gained=sorted(plus),lost=sorted(minus),shared=sorted(left&right&mal))
        row = dict(arm=a,ref=b,gain=len(plus),loss=len(minus),shared=len(left&right&mal),
                   overlap=len(left&right),replaced=len(left-right),delta_hits=len(plus)-len(minus),
                   **{f"fold{f}":len(set(ids)&plus)-len(set(ids)&minus) for f,ids in enumerate(keys)})
        for name,t,scale in zip(("capture","ap","auc"),draws[a]-draws[b],(100,1,1)):
            row[name+"_delta"] = scale*(by[a][name]-by[b][name])
            row[name+"_draws"] = int(np.isfinite(t).sum())
            row[name+"_low"],row[name+"_high"] = np.nanquantile(t,[.025,.975])
        pairs.append(row)
    freeze(PRIVATE/"paired_changes.json",changes)
    for name,rows in dict(MAIN_COMPARISON=summary,FOLD_COMPARISON=folds,K_CURVES=curves,
        PAIRWISE=pairs,SKIN_GROUP_SUMMARY=groups,TONE_CONFUSION=confusion,
        STACK_COMPARISON=[r for r in summary if r["arm"].startswith("M")],
        RETRIEVAL_ABLATIONS=[r for r in summary if r["arm"].startswith("T")],
        ROUTING_COMPARISON=[dict(by[a],logical_calls=sum(len(r[a]) for r in routes),
                           mode="offline replay") for a in ROUTES]).items():
        table(name,rows)
    print("Verified frozen queues and metrics",len(arms),"arms",len(pairs),"paired contrasts")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    evaluate()

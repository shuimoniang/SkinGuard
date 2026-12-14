"""Additional sealed comparisons, disconnected from primary arm selection."""
from collections import Counter
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from phase10_transfer_evaluate import table, sealed
from phase10_transfer_roles import PUBLIC, PRIVATE, load, freeze, fp, slot
from phase7_common import K, N, filehash, order
from skinguard.phase10_transfer.statistics import draw_weights, paired_delta


def evaluate():
    primary = sealed()
    extra = [load(PRIVATE/str(f)/"optional_rank.json") for f in range(4)]
    lock = load(PUBLIC/"OPTIONAL_SEAL.json")
    assert lock["hashes"]==list(map(fp,extra))
    assert lock["core"]==filehash(PUBLIC/"RANKING_SEAL.json")
    assert lock["fit"]==filehash(PUBLIC/"OPTIONAL_FIT.json")
    for f,p in enumerate(extra):
        for a in ("R5","R6","R7"):
            assert p["scores"][a].keys()==primary[f]["scores"]["T05"].keys()
            assert order(p["scores"][a])==p["queues"][a]
    from phase7_roles import cohort
    truth = {slot(c):r for c,r in cohort().items()}
    mal = {s for s,r in truth.items() if r["y"]}
    pools = [sorted(p["scores"]["T05"]) for p in primary]
    y = [np.array([int(s in mal) for s in ids]) for ids in pools]
    rng = np.random.default_rng(20261213)
    weights = [draw_weights([truth[s]["cluster"] for s in ids],rng) for ids in pools]
    scores,selected,queues = {},{},{}
    rows,summary,curves,groups,pairs = [],[],[],[],[]
    changes = {}
    for a in ("T05","R5","R6","R7"):
        packs = primary if a=="T05" else extra
        selected[a],scores[a],queues[a] = [],[],set()
        part = []
        for f,(pack,ids,t) in enumerate(zip(packs,pools,y)):
            ranked = pack["queues"][a]
            q = set(ranked[:K[f]])
            queues[a].update(q)
            z = np.array([pack["scores"][a][s] for s in ids])
            scores[a].append(z)
            selected[a].append(np.array([s in q for s in ids]))
            prob = np.array([pack["probs"][a][s] for s in ids])
            hits = len(q&mal)
            cut = pack["scores"][a][ranked[K[f]-1]]
            ties = sum(pack["scores"][a][s]==cut for s in q) if pack["scores"][a][ranked[K[f]]]==cut else 0
            part.append(dict(arm=a,fold=f,n=len(t),fn=sum(t),k=K[f],hits=hits,capture=hits/sum(t),
                precision=hits/K[f],residual=sum(t)-hits,ap=average_precision_score(t,z),
                auc=roc_auc_score(t,z),brier=np.mean((t-prob)**2),logloss=log_loss(t,prob),
                levels=len(set(z)),largest=max(Counter(z).values()),ties=ties))
        rows.extend(part)
        h = len(queues[a]&mal)
        summary.append(dict(arm=a,n=590,fn=81,k=117,hits=h,capture=h/81,precision=h/117,residual=81-h,
                       **{m:np.average([r[m] for r in part],weights=N) for m in ("ap","auc","brier","logloss")}))
        for pct in (10,15,20,25,30):
            q = set().union(*(p["queues"][a][:n*pct//100] for p,n in zip(packs,N)))
            curves.append(dict(arm=a,percent=pct,k=len(q),hits=len(q&mal),capture=len(q&mal)/81))
        for g in sorted({r["group"] for r in truth.values()}):
            neg = {s for ids in pools for s in ids if truth[s]["group"]==g}
            groups.append(dict(arm=a,group=g,negative=len(neg),fn=len(neg&mal),reviewed=len(neg&queues[a]),
                               hits=len(neg&mal&queues[a])))
    draws = paired_delta(y,weights,selected,scores,N)
    for r in summary[1:]:
        a = r["arm"]
        plus,minus = (queues["T05"]-queues[a])&mal,(queues[a]-queues["T05"])&mal
        changes[a] = dict(gained=sorted(plus),lost=sorted(minus))
        result = dict(arm="T05",ref=a,gain=len(plus),loss=len(minus),overlap=len(queues[a]&queues["T05"]))
        for name,z in zip(("capture","ap","auc"),draws["T05"]-draws[a]):
            result[name+"_delta"] = (summary[0][name]-r[name])*(100 if name=="capture" else 1)
            result[name+"_low"],result[name+"_high"] = np.nanquantile(z,[.025,.975])
        pairs.append(result)
    freeze(PRIVATE/"optional_changes.json",changes)
    for name,records in dict(MAIN=summary,FOLDS=rows,SKIN=groups,K_CURVES=curves,PAIRWISE=pairs).items():
        table("OPTIONAL_"+name,records)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    evaluate()

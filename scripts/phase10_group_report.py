"""Post-seal descriptive accounting only."""
import numpy as np
from sklearn.metrics import average_precision_score
from phase10_transfer_evaluate import sealed, table
from phase10_transfer_roles import PRIVATE, load, slot
from phase7_common import K


def report():
    packs = sealed()
    from phase7_roles import cohort
    truth = {slot(c):r for c,r in cohort().items()}
    groups,distributions = [],[]
    for f,p in enumerate(packs):
        role = load(PRIVATE/str(f)/"roles.json")
        for pool in ("cal_scores","held_scores"):
            for name in ("S04","S06"):
                v = [r[name] for r in role[pool].values()]
                distributions.append(dict(fold=f,role=pool,signal=name,n=len(v),mean=np.mean(v),sd=np.std(v)))
    for a in ("V01","V01_FairCal","T01","T01_FairCal","T04","T05","T05_FairCal","V05","U30"):
        for g in sorted({r["group"] for r in truth.values()}):
            reviewed = hits = 0
            prob,y = [],[]
            for f,p in enumerate(packs):
                keys = [s for s in p["scores"][a] if truth[s]["group"]==g]
                selection = set(p["queues"][a][:K[f]])&set(keys)
                reviewed += len(selection)
                hits += sum(truth[s]["y"] for s in selection)
                y.extend(truth[s]["y"] for s in keys)
                prob.extend(p["probs"][a][s] for s in keys)
            supported = sum(y)>=5
            groups.append(dict(arm=a,group=g,n=len(y),fn=sum(y),reviewed=reviewed,hits=hits,
                pooled_ap=average_precision_score(y,prob) if supported else None,
                brier=np.mean((np.array(prob)-y)**2) if supported else None,
                status="DESCRIPTIVE" if supported else "NOT_SUPPORTED"))
    table("SKIN_CALIBRATION",groups)
    table("UPSTREAM_DISTRIBUTIONS",distributions)


if __name__=="__main__" and __debug__:
    report()

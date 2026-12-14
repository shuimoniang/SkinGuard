"""Conditional bootstrap of locked scores and fixed queues with component weights."""
import numpy as np


def draw_weights(clusters, rng, count=2200):
    groups, indices = np.unique(clusters, return_inverse=True)
    n = len(groups)
    return rng.multinomial(n,np.full(n,1/n),size=count)[:,indices]


def weighted_curves(y, score, weights):
    """Compute tie-aware AP and AUC on each reweighted fold."""
    ix = np.argsort(-np.asarray(score),kind="stable")
    y = np.asarray(y)[ix]
    x = np.asarray(score)[ix]
    w = weights[:,ix]
    starts = np.r_[0,np.flatnonzero(np.diff(x))+1]
    pos = np.add.reduceat(w*y,starts,axis=1)
    neg = np.add.reduceat(w*(1-y),starts,axis=1)
    tp,fp = pos.cumsum(axis=1),neg.cumsum(axis=1)
    with np.errstate(divide="ignore",invalid="ignore"):
        precision = np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=tp+fp>0)
        ap = (precision*pos).sum(axis=1)/tp[:,-1]
        auc = ((tp-.5*pos)*neg).sum(axis=1)/(tp[:,-1]*fp[:,-1])
    return ap,auc


def paired_delta(y, weights, selected, score, fold_sizes):
    """Return draws by arm. Use frozen original n weights across the four folds."""
    denominator = sum(w@t for w,t in zip(weights,y))
    if np.min(denominator)<=0:
        raise ValueError("Bootstrap FN denominator is zero")
    draws = {}
    for arm,predictions in score.items():
        hits = sum(w@(t*mask) for w,t,mask in zip(weights,y,selected[arm]))
        metrics = [weighted_curves(t,s,w) for t,s,w in zip(y,predictions,weights)]
        ap,auc = np.average(metrics,axis=0,weights=fold_sizes)
        draws[arm] = np.stack([100*hits/denominator,ap,auc])
    return draws

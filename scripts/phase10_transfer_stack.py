"""Nested regularization selection for the secondary M00 stack."""
import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from phase4_nested import train_and_score, get_embeddings, group_folds, read_image
from skinguard.phase3_monet import MONET, assets_directory, load_encoder, observation
from skinguard.phase4_value import numeric_observation
from skinguard.phase10_transfer.fusion import fit, apply
from phase9_refs import predict
from phase10_transfer_roles import PRIVATE, OLD, PUBLIC, P0, slot, fp, load, freeze, Path

GRID = [.0005,.001,.002,.005,.01,.05,.1,1.]


def matrix(data, scores):
    pairs = sorted((slot(c),r) for c,r in data.items() if slot(c) in scores)
    assert len(pairs)==len(scores)
    return {s:[r["logit"],r["second"][1], *logit(np.clip(
        [scores[s][a] for a in ("S04","S06")],1e-6,1-1e-6)).tolist()] for s,r in pairs}


def run():
    root = Path(".runtime")
    vectors = [get_embeddings(root,k)["values"] for k in ("base","second")]
    groups = load(OLD/"components.json")
    bank = load(P0/"bank.json") | load(OLD/"extra.json")
    raw = {r["id"]:r for r in load(root/"data/runtime.json") if slot(r["id"]) in groups}
    eligible = load(P0/"eligible.json")
    encoder = None
    extra = PRIVATE/"stack_monet"
    extra.mkdir(exist_ok=True)
    inner = load(P0/"inner.json")
    outer = load(root/"phase4/nested_predictions.json")["folds"]
    report = {}
    for f in range(4):
        folder = PRIVATE/str(f)
        roles = load(folder/"roles.json")
        y = roles["library"]
        key = f"{f}-{roles['inner']}"
        data = inner[key]
        refs = load(OLD/f"refs{f}.json")[key]["train"]
        x = matrix(data["risk_oof"],refs)
        losses = {c:[] for c in GRID}
        proofs = []
        for j in range(4):
            deep = load(OLD/f"deep-{key}-{j}.json")
            valid = [slot(c) for c,i in data["inner_fold_by_id"].items() if i==j and slot(c) in x]
            assert not {groups[s] for s in valid} & {groups[slot(c)] for c in deep["split"]}
            train = {}
            for k in range(4):
                # Deeper OOF heads for stack tuning exclude both the tuning and feature validation components.
                rows = [dict(id=c,cluster=groups[slot(c)],patient=groups[slot(c)],y=y[slot(c)])
                        for c,i in sorted(deep["split"].items()) if i!=k]
                split = group_folds(rows,{r["id"]:r["y"] for r in rows})
                pool = {}
                for m in range(4):
                    parts = [[r for r in rows if (split[r["id"]]-m)%4 in mask]
                             for mask in ((2,3),(1,),(0,))]
                    (a,_),(b,_) = [train_and_score(v,*parts) for v in vectors]
                    pool.update({c:dict(p=p,logit=l,second=list(b[c][:2]))
                                 for c,(p,l,flag) in a.items() if not flag})
                val = {c:r for c,r in deep["train"].items() if deep["split"][c]==k}
                assert not {groups[slot(c)] for c in pool} & {groups[slot(c)] for c in val}
                for c in pool.keys()-bank.keys():
                    path = extra/(slot(c)+".json")
                    if not path.exists():
                        value = None
                        if eligible[c]:
                            if encoder is None:
                                encoder = load_encoder(assets_directory(root))
                            r = raw[c]
                            value = numeric_observation(MONET,observation(r["file_hash"],encoder.score(read_image(r))))
                        freeze(path,value)
                    bank[c] = load(path)
                z,_ = predict(pool,val,{c:y[slot(c)] for c in pool},bank)
                train.update(matrix(val,z))
            assert train.keys()=={slot(c) for c in deep["train"]}
            proofs.append(dict(fold=j,n=len(train),valid=len(valid),features=fp(train),split=fp(deep["split"])))
            for c in GRID:
                head = fit(list(train.values()),[y[s] for s in train],c)
                p = expit(apply(head,[x[s] for s in valid]))
                losses[c].append(float(log_loss([y[s] for s in valid],p,labels=[0,1])))
            print(f,j,len(train),len(valid),flush=True)
        best = min(GRID,key=lambda c:(np.mean(losses[c]),c))
        head = fit(list(x.values()),[y[s] for s in x],best)
        scores = {}
        for part,source in [("cal",data),("held",outer[str(f)])]:
            features = matrix(source["outer_hold"],roles[part+"_scores"])
            scores[part] = dict(zip(features,expit(apply(head,list(features.values()))).tolist()))
        freeze(folder/"stack.json",scores)
        report[str(f)] = dict(head=head,losses={str(k):v for k,v in losses.items()},proofs=proofs,
                              scores=fp(scores),training=fp(x))
    freeze(PUBLIC/"STACK_FIT.json",report)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run()

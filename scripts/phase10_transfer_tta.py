"""Secondary raw/TTA representation mirror. CPU-only, frozen development slots."""
import time
import numpy as np
from PIL import ImageOps
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from skinguard.vision import get_embeddings, load_encoder, preview, ready_features, read_image
from skinguard.phase10_transfer.fusion import fit, apply
from phase10_transfer_roles import PRIVATE, PUBLIC, OLD, P0, load, slot, fp, freeze, Path
from phase7_common import filehash

GRID = [.0005,.001,.002,.005,.01,.05,.1,1.]
ROOT = Path(".runtime")
OUT = PRIVATE/"tta"


def extract():
    OUT.mkdir(exist_ok=True)
    slots = sorted(load(OLD/"components.json"))
    rows = {slot(r["id"]):r for r in load(ROOT/"data/runtime.json") if slot(r["id"]) in slots}
    assert sorted(rows)==slots
    result = []
    for kind in ("base","second"):
        encoder,device = load_encoder(ROOT,kind)
        assert device.type=="cpu"
        cached = get_embeddings(ROOT,kind)["values"]
        raw = np.stack([cached[rows[s]["id"]] for s in slots])
        augmented = []
        for i in range(0,len(slots),8):
            path = OUT/f"{kind}{i}.npy"
            if not path.exists():
                batch = []
                for s in slots[i:i+8]:
                    im = read_image(rows[s])
                    w,h = im.size
                    batch.extend(preview(v) for v in (ImageOps.mirror(im), ImageOps.flip(im),
                                 im.crop((.05*w,.05*h,.95*w,.95*h))))
                values = ready_features(encoder,device,kind,batch)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.save(stream,values.reshape(-1,3,raw.shape[1]).sum(1))
                tmp.replace(path)
            augmented.append(np.load(path, allow_pickle=False))
            if i%160==0:
                print(kind,i,flush=True)
        result.extend([raw,(raw+np.vstack(augmented))/4])
    return dict(zip(slots,zip(*result)))


def logits(vectors, train, valid, y, tone):
    strata = [(y[s],tone[s]) for s in train]
    weights = [len(train)/(len(set(strata))*strata.count(t)) for t in strata]
    outputs = []
    for k in range(4):
        scale = StandardScaler()
        x = scale.fit_transform([vectors[s][k] for s in train])
        model = LogisticRegression(C=.01,max_iter=2000,random_state=20261213)
        model.fit(x,[y[s] for s in train],sample_weight=weights)
        assert model.n_iter_[0]<2000
        outputs.append(model.decision_function(scale.transform([vectors[s][k] for s in valid])))
    return dict(zip(valid,np.column_stack(outputs).tolist()))


def run():
    lock = dict(code=filehash(__file__),views=["raw","mirror","flip","center90"],
                preprocessing="original RGB, preview and ready_features per view, mean of four",
                heads="StandardScaler, LR C=.01, inverse frequency (label,FIT pair or unknown)",
                stack_grid=GRID,selection="mean grouped nested logloss, ties smaller C",
                features=["F","F_TTA","D","D_TTA"],arms=["M01","M01_R1","M01_Z0","M01_K1"])
    freeze(PUBLIC/"TTA_LOCK.json",lock)
    start = time.time()
    vectors = extract()
    groups = load(OLD/"components.json")
    inner = load(P0/"inner.json")
    report = {}
    for f in range(4):
        folder = PRIVATE/str(f)
        roles = load(folder/"roles.json")
        y = roles["library"]
        meta = load(folder/"metadata.json")
        tone = {s:next((g for g in ["12","34","56"] if r["tone"] in g),"unknown") for s,r in meta.items()}
        key = f"{f}-{roles['inner']}"
        data = inner[key]
        split = {slot(c):i for c,i in data["inner_fold_by_id"].items()}
        assert split.keys()==y.keys()
        neg = {slot(c) for c,r in data["risk_oof"].items() if not r["base"]}
        def build(fit_ids, targets):
            assert not {groups[s] for s in fit_ids} & {groups[s] for s in targets}
            return logits(vectors,sorted(fit_ids),sorted(targets),y,tone)
        folds = [{s for s,i in split.items() if i==j} for j in range(4)]
        loss = {str(c):[] for c in GRID}
        oof = {}
        for j,held in enumerate(folds):
            val = build(y.keys()-held,held&neg)
            oof.update(val)
            train = {}
            for i,other in enumerate(folds):
                if i!=j:
                    train.update(build(y.keys()-held-other,other&neg))
            for c in GRID:
                model = fit(list(train.values()),[y[s] for s in train],c)
                p = expit(apply(model,list(val.values())))
                loss[str(c)].append(float(log_loss([y[s] for s in val],p,labels=[0,1])))
        assert oof.keys()==neg
        c = min(GRID,key=lambda v:(np.mean(loss[str(v)]),v))
        head = fit(list(oof.values()),[y[s] for s in oof],c)
        queries = build(y.keys(),roles["cal_scores"].keys()|roles["held_scores"].keys())
        scores = dict(zip(queries,expit(apply(head,list(queries.values()))).tolist()))
        freeze(folder/"tta_features.json",dict(oof=oof,query=queries))
        freeze(folder/"tta.json",scores)
        report[str(f)] = dict(head=head,loss=loss,oof=fp(oof),queries=fp(queries),scores=fp(scores))
    freeze(PUBLIC/"TTA_FIT.json",dict(folds=report,sha=fp([filehash(p) for p in sorted(OUT.glob("*.npy"))])))
    print("CPU wall",time.time()-start)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run()

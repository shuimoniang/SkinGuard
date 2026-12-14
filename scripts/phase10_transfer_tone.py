"""F00 and numerical FairCal priors. No target skin annotations."""
import numpy as np
from PIL import Image
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skinguard.phase10_transfer.retrieval import combine
from skinguard.vision import get_embeddings
from phase10_transfer_roles import OLD, PRIVATE, PUBLIC, freeze, load, slot, fp, Path


def ita(path):
    rgb = np.asarray(Image.open(path).convert("RGB"),dtype=float)/255
    h,w = rgb.shape[:2]
    y,x = np.ogrid[:h,:w]
    y,x = y/h,x/w
    rim = (y>=.05)&(y<.95)&(x>=.05)&(x<.95)
    rim &= ~((x>=.25)&(x<=.75)&(y>=.25)&(y<=.75))
    rgb = rgb[rim & (rgb.max(axis=2)>=30/255)]
    linear = np.where(rgb>.04045, ((rgb+.055)/1.055)**2.4,rgb/12.92)
    yz = linear @ np.array([[.212671,.715160,.072169],[.019334,.119193,.950227]]).T / [1.,1.08883]
    u,v = np.where(yz>.008856,np.cbrt(yz),7.787*yz+16/116).T
    light, b = 116*u-16, 200*(u-v)
    mask = (light>=10)&(light<=95)
    valid = int(mask.sum())
    b = np.where(abs(b)<1e-6,np.where(b>=0,1e-6,-1e-6),b)
    angle = float(np.median(np.degrees(np.arctan((light[mask]-50)/b[mask])))) if valid>=.1*h*w else None
    return dict(ita=angle,pixels=valid,fraction=valid/(h*w))


def offset(scores, predicted):
    global_q = np.quantile(list(scores.values()),.8)
    out = {}
    for g in ("12","34","56","unknown"):
        values = [v for s,v in scores.items() if predicted[s]["group"]==g]
        ok = len(values)>=10 and g in ("12","34")
        out[g] = dict(n=len(values),status="SUPPORTED" if ok else "NOT_SUPPORTED",
                      delta=float(np.quantile(values,.8)-global_q) if ok else 0.)
    return out


def run():
    ids = sorted(load(OLD/"components.json"))
    path = PRIVATE/"ita.json"
    if not path.exists():
        freeze(path,{s:ita(OLD/(s+".jpg")) for s in ids})
    stats = load(path)
    matrices = []
    for k in ("base","second"):
        vec = {slot(c):v for c,v in get_embeddings(Path(".runtime"),k)["values"].items()}
        matrices.append(np.stack([vec[s] for s in ids]))
    features = dict(zip(ids,np.column_stack((combine(*matrices),[(stats[s]["ita"] or 0)/50 for s in ids]))))
    from phase7_common import P0
    inner = load(P0/"inner.json")
    summary = {}
    for f in range(4):
        folder = PRIVATE/str(f)
        roles = load(folder/"roles.json")
        meta = load(folder/"metadata.json")
        key = f"{f}-{roles['inner']}"
        split = {slot(c):j for c,j in inner[key]["inner_fold_by_id"].items()}
        assert split.keys()==meta.keys()==roles["library"].keys()
        truth = {s:next((g for g in ["12","34","56"] if r["tone"] in g),"unknown") for s,r in meta.items()}
        pred = {}
        for j in range(5):
            train = [s for s,g in truth.items() if g!="unknown" and split[s]!=j]
            valid = [s for s in split if split[s]==j] if j<4 else list(roles["held_scores"])+list(roles["cal_scores"])
            model = make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=2000,random_state=20261213))
            model.fit([features[s] for s in train],[truth[s] for s in train])
            for s,p in zip(valid,model.predict_proba([features[s] for s in valid])):
                group = str(model.classes_[p.argmax()]) if p.max()>=.5 and stats[s]["ita"] is not None else "unknown"
                pred[s] = dict(group=group,confidence=float(p.max()))
        freeze(folder/"tone.json",pred)
        refs = load(OLD/f"refs{f}.json")[key]["train"]
        b = {s:r["S04"] for s,r in refs.items() if not roles["library"][s]}
        counts = {g:list(truth.values()).count(g) for g in ("12","34","56","unknown")}
        assert counts["56"]<10
        summary[str(f)] = dict(counts=counts,predictions=fp(pred),probability=offset(b,pred),
                               logit=offset({s:logit(np.clip(v,1e-6,1-1e-6)) for s,v in b.items()},pred))
    freeze(PUBLIC/"FAIRCAL_PRIOR.json",dict(folds=summary,ita_hash=fp(stats),
          missing=sum(r["ita"] is None for r in stats.values()),C=.05,min_confidence=.5))


if __name__=="__main__":
    run()

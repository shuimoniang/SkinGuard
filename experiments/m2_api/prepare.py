"""Rebuild B/Q using historical V6 grid and DMY feature banks. Project P1/P2 for all targets."""
import sys,json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from PIL import Image
sys.path[:0]=['replay/src','SkinGuard/scripts/film4']
from skinguard.phase11_data import WORK,design,load_clean_split,combined_norm_vecs,GROUPS,read_json
from skinguard.phase11_fit import fit_model,offsets,fair,operating_point
from skinguard.phase11_archive import Archive
from skinguard.phase11_collect import ranked_pairs
import upgrade as up
from observations import measure
out=Path('m2')
df=load_clean_split()
ids=df.DDI_ID.to_numpy()
a=np.load(WORK/'features.npz')
assert np.array_equal(a['ddi_ids'],ids)
base=combined_norm_vecs(a,np.arange(len(ids)))
sim=base@base.T
optical=out/'optical.json'
if not optical.exists():
    raw={}
    for i in ids:
        with Image.open(up.FILES/f'{i:06d}.png') as im:
            raw[str(i)]=measure(im)
    optical.write_text(json.dumps(raw))
obs=read_json(optical)
def get(name):
    path=out/'bio'/(name+'_bio.npz')
    meta=read_json(path.with_suffix('.json'))
    assert up.sha(path)==meta['file'] and meta['model']==up.MODEL_SHA
    v=np.load(path)['emb'].astype(float)
    return meta['entries'],up.norm(v[:,0]+v[:,1]),up.norm(v[:,2])
dr,full,detail=get('ddi')
pr,pf,pc=get('pad')
assert len(pr)==1240 and [r['id'] for r in dr]==ids.tolist()
assert len({r['sha'] for r in dr+pr})==len(dr)+len(pr)
ext,rank,psim,_=up.prep_external(full,detail,pf,pc,pr)
# Generate potential outcomes before applying the M2 routing mask.
sys.path.extend(['m2','SkinGuard/knowledge_lab_20261217'])
from protocol import image_path,sha
from observations import descriptors
from lookup import Guide
guide=Guide()
hashes=[sha(image_path(i)) for i in ids]
rows=[]
old={(r['fold'],r['id']):r for r in read_json(out/'inputs.json')}
for fold,(name,f,c,d,e,inner) in enumerate(design(df)):
    if fold==5:break
    vis=np.load(WORK/name/'vision.npz')
    x=np.full((len(ids),6),np.nan)
    x[:,0]=vis['stack'][:,0]
    x[:,4:]=ext
    y=df.y.to_numpy()
    roles={i:t for t,part in zip('FCDE',[f,c,d,e]) for i in part}
    for u,v in list(inner)+[(f,np.r_[c,d,e])]:
        assert not set(u)&set(v) and set(u)<=set(f)
        cues=descriptors(obs,ids,u)
        for feat,col in [(full,1),(detail,3)]:
            x[v,col]=fit_model(feat[u],y[u],.005).decision_function(feat[v])
        for i in v:
            refs=ranked_pairs(sim[i],y,u,ids)[:4]
            rest=u[~np.isin(u,refs)]
            bsim=full[i]@full.T
            fresh=ranked_pairs(bsim,y,rest,ids)[:4]
            x[i,2]=np.mean(bsim[fresh[::2]]-bsim[fresh[1::2]])
            result=guide._from_refs([df.disease.iloc[j] for j in refs],cues[i])
            r=dict(fold=fold,id=int(ids[i]),role=roles[i],refs=ids[refs].tolist(),
                   images=[hashes[j] for j in [i,*refs]],cards=[g['id'] for g in result['comparisons']],
                   obs={'red':0})
            if roles[i] in 'CE':
                prev=old[fold,int(ids[i])]
                assert all(prev[k]==r[k] for k in r if k!='obs')
            rows.append(r)
    assert np.isfinite(x).all()
    np.savez(f'm2_api/{name}.npz',x=x,est=np.array(GROUPS)[vis['tones'].argmax(1)],ids=ids)
assert len(rows)==3255
Path('m2_api/inputs.json').write_text(json.dumps(rows))

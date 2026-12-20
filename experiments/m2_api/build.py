from collect import rows,job,out,model
import json
import pandas as pd
import numpy as np

seen=set()
records=[]
for r in rows:
    diffs=[]
    for v in (0,1):
        k,_=job(r,v)
        item=json.loads((out/'cache'/f'{k}.json').read_text())
        assert item['key']==k and item['rev']==v and item['model']==model and item['served']==model and item['b']+item['a']==100 and 0<=item['b']<=100
        diffs.append((item['b']-item['a'])/100*(1-2*v))
        seen.add(k)
    records.append(dict(id=r['id'],role=r['role'],fold=r['fold'],zM2=np.mean(diffs)))
assert len(seen)==6402
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from skinguard.phase11_data import load_clean_split
from pathlib import Path
RUN=Path("m2_api")
ARMS=["M2"]
from fusion import fuse
df=fuse(records,RUN).merge(pd.read_csv(Path('m2/numeric.csv'),float_precision='round_trip'),on=['id','role','fold'],validate='1:1')
assert len(df)==1051
for col in ['p1','p2','cut1','cut2']:
    test=df[df.role=='E']
    assert np.allclose(test[col],test[col+'_orig'],rtol=0,atol=1e-9),col
truth=load_clean_split().set_index('DDI_ID').y
pred=[]
cal=[]
for fold,g in df.groupby('fold'):
    c=g[g.role=='C']
    e=g[g.role=='E'].copy()
    assert len(c)==80 and not set(c.id)&set(e.id)
    for arm in ARMS:
        col='z'+arm
        fit=LogisticRegression(C=1).fit(c[[col]].values,truth.loc[c.id].values)
        e[arm]=fit.predict_proba(e[[col]].values)[:,1]
        cal.append(dict(fold=fold,arm=arm,slope=fit.coef_[0,0],bias=fit.intercept_[0]))
    pred.append(e)
x=pd.concat(pred,ignore_index=True)
assert x.id.nunique()==len(x)==651
x['P0_only']=x.M2
x['y']=truth.loc[x.id].values
x.to_csv(RUN/'calibrated.csv',index=False)
pd.DataFrame(cal).to_csv(RUN/'calibration.csv',index=False)
out=RUN/'results'
out.mkdir(exist_ok=True)
initial=[]
route=[]
paths=[]
for arm in ['baseline','P0_only','M2']:
    base=expit(logit(.95*x.B+.05*x.Q)-x.offset)
    p=base if arm=='baseline' else expit(logit(.80*x.B+.05*x.Q+.15*x[arm])-x.offset)
    p1=x.p1_new if arm=='M2' else x.p1
    p2=x.p2_new if arm=='M2' else x.p2
    hit=p>=x.cut
    gray=p.between(.35,.65)
    cross=hit!=(base>=x.cut)
    for fold in ['all',*range(5)]:
        mask=x.fold>=0 if fold=='all' else x.fold==fold
        y=x.y[mask]
        s=p[mask]
        initial.append(dict(arm=arm,fold=fold,n=len(y),auc=roc_auc_score(y,s),
            ap=average_precision_score(y,s),brier=np.mean((s-y)**2),
            fn=((y==1)&~hit[mask]).sum(),fp=((y==0)&hit[mask]).sum(),
            correct=(y==hit[mask]).sum(),gray=gray[mask].sum(),cross=cross[mask].sum()))
    for extra in (False,True):
        one=gray|(extra&cross)
        two=one&p1.between(.35,.65)
        hand=two&p2.between(.35,.65)
        final=np.where(two,p2,np.where(one,p1,p))
        cut1,cut2=(x.cut1_new,x.cut2_new) if arm=='M2' else (x.cut1,x.cut2)
        cut=np.where(two,cut2,np.where(one,cut1,x.cut))
        positive=final>=cut
        ok=positive==x.y
        route.append(dict(arm=arm,extra=extra,p1=one.sum(),p2=two.sum(),handoff=hand.sum(),
            auto=(~hand).sum(),correct=(ok&~hand).sum(),accuracy=ok[~hand].mean(),
            fn=((x.y==1)&~positive&~hand).sum(),fp=((x.y==0)&positive&~hand).sum()))
        paths.append(pd.DataFrame(dict(id=x.id,fold=x.fold,arm=arm,extra=extra,p=p,hit=hit,y=x.y,
            one=one,two=two,p1=p1,p2=p2,hand=hand,final=final,positive=positive)))
table=pd.DataFrame(initial)
table.to_csv(out/'initial.csv',index=False)
pd.DataFrame(route).to_csv(out/'routes.csv',index=False)
print(table[table.fold=='all'].to_string(index=False))
print(pd.DataFrame(route).to_string(index=False),flush=True)
paths=pd.concat(paths,ignore_index=True)
paths.to_csv(RUN/'paths.csv',index=False)
def view(arm,extra):
    return paths[(paths.arm==arm)&(paths.extra==extra)].reset_index(drop=True)
def interval(delta,fold):
    rng=np.random.default_rng(42)
    draws=np.zeros(5000)
    for f in range(5):
        part=np.asarray(delta)[np.asarray(fold)==f]
        draws+=rng.choice(part,(5000,len(part))).sum(1)
    return np.percentile(draws,[2.5,97.5])
pairs=[]
for control in ['baseline','P0_only']:
    for stage in ['initial','gray','extra']:
        a,b=[view(k,stage=='extra') for k in ['M2',control]]
        assert a.id.equals(b.id)
        keep=~(a.hand|b.hand) if stage!='initial' else a.id>0
        col='hit' if stage=='initial' else 'positive'
        delta=((a[col]==a.y).astype(int)-(b[col]==b.y).astype(int))[keep]
        lo,hi=interval(delta,a.fold[keep])
        pairs.append(dict(control=control,stage=stage,n=keep.sum(),fixed=(delta==1).sum(),
            harmed=(delta==-1).sum(),net=delta.sum(),low=lo,high=hi))
pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
print(pd.DataFrame(pairs).to_string(index=False))

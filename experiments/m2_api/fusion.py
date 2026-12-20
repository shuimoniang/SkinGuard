import numpy as np
import pandas as pd
from scipy.special import expit
from skinguard.phase11_data import design,load_clean_split
from skinguard.phase11_fit import fit_model,offsets,fair,operating_point,linear_params,apply_linear

def fuse(records,run):
    data=load_clean_split()
    y=data.y.to_numpy()
    ids=data.DDI_ID.to_numpy()
    table=pd.DataFrame(records)
    weights=[]
    for fold,(name,f,c,d,e,inner) in enumerate(design(data)):
        if fold==5:break
        a=np.load(f'm2_api/{name}.npz')
        assert np.array_equal(ids,a['ids'])
        g=table[table.fold==fold].set_index('id').loc[ids]
        for role,ix in zip('FCDE',(f,c,d,e)):
            assert (g.role.iloc[ix]==role).all()
        z=g.zM2.to_numpy()
        assert np.isfinite(z).all()
        for stage,n in enumerate((3,6),1):
            orig=a['x'][:,:n]
            plus=np.insert(orig,3,z,axis=1)
            assert plus.shape==(651,n+1) and np.array_equal(plus[:,3],z)
            for suffix,x in [('_orig',orig),('_new',plus)]:
                fit=fit_model(x[f],y[f],.15)
                params=linear_params(fit)
                raw=apply_linear(params,x)
                delta=offsets(raw[c],y[c],a['est'][c])
                score=fair(raw,a['est'],delta)
                cut=expit(operating_point(y[d],score[d])['threshold'])
                table.loc[(table.fold==fold)&(table.role=='E'),f'cut{stage}{suffix}']=cut
                lookup=dict(zip(ids,expit(score)))
                mask=table.fold==fold
                table.loc[mask,f'p{stage}{suffix}']=table.id[mask].map(lookup)
                weights.append(dict(fold=fold,stage=stage,dim=x.shape[1],cut=cut,
                                    **{f'w{i+1}':w for i,w in enumerate(params['weights'])}))
    pd.DataFrame(weights).to_csv(run/'weights.csv',index=False)
    return table

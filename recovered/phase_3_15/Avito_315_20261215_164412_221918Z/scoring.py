import json,hashlib,zipfile,io,datetime
import numpy as np,pandas as pd
from pathlib import Path
protocol="""Avito 3.15 | Pre-test plan, 15 December 2026
Scope: retrospective prediction of Avito deal_probability on the available image subset. No causal or live-deployment inference. Label maturity unverified.
Use the Phase 3.2 row order. Train March 15–24 (196984), validation March 25–26 (39435), holdout March 27–April 7 (41747) in 2017. No validation refitting. Retain all readable matches in the primary analysis. Earlier audits inspected coverage and repeat flags, not holdout performance.
Primary: paired RMSE(no_clip) minus RMSE(clip) on all holdout listings. Both use metadata, MiniLM, image_top_1 and five quality features. Only the second adds CLIP. This measures the incremental value of CLIP. Average predictions before scoring. Use the unchanged 3.3B MTP and MTPI MLPs (8 epochs, batch 1024, AdamW lr .001, dropout .25) with seeds 42,17,73,101,202. No clipping or thresholding. Reproduce validation per seed before scoring.
Secondary: fixed blend versus 3.8 context residual model, not the post-hoc 3.9 winner. Use 3.8 feature order, training-only scaling and categories. Fixed CLIP weight fitted on paired March 22–24 predictions from March 15–21 models. LightGBM residual, 120 trees, 8 leaves, minimum child 400, rate .04, seed 42. If secondary replication fails, report unavailable, no substitution.
Report MAE and R2 alongside RMSE. Pointwise 95% seller-cluster delta intervals conditional on fitted models. Only primary interval is confirmatory. Report gains and uncertainty regardless of sign. No minimum practical effect established. Sensitivity: exclude sellers seen in training and all flagged repeats together. Descriptive only: zero and positive targets. Near-duplicate detection approximate.
Before test labels: lock ordered test IDs, predictions and code with SHA-256. Verify all row counts, identities, inputs, validation metrics and finite predictions. Score once. No test-informed tuning, model changes or subgroup selection."""
def digest(b): return hashlib.sha256(b).hexdigest()
def score(data,models):
    assert data.item_id.is_unique and data.user_id.notna().all()
    assert data.target.between(0,1).all()
    assert all(data[k].isin(['True','False']).all() for k in ['seller_seen_train','possible_repeat_earlier','exact_earlier'])
    rows=[]
    masks={'all':np.ones(len(data),bool),'joint':data[['seller_seen_train','possible_repeat_earlier','exact_earlier']].eq('False').all(axis=1),'zero':data.target.eq(0),'positive':data.target.gt(0)}
    for g,mask in masks.items():
        d=data.loc[mask]
        if len(d)<2:continue
        seller=pd.factorize(d.user_id)[0]
        y=d.target.to_numpy()
        def get(k):
            e=d[k].to_numpy()-y
            assert np.isfinite(e).all()
            r=np.sqrt(np.mean(e**2))
            assert r>0
            total=np.sum((y-y.mean())**2)
            return r,np.abs(e).mean(),1-np.sum(e**2)/total if total>0 else np.nan,np.bincount(seller,weights=(e**2-r*r)/(2*r*len(e)))
        for a,b in models:
            x,m,s,h=get(a)
            z,n,t,f=get(b)
            margin=1.96*np.linalg.norm(h-f)
            rows.append([g,len(d),a,b,x,z,x-z,x-z-margin,x-z+margin,m,n,s,t])
    return pd.DataFrame(rows,columns='group n base model base_rmse rmse gain low high base_mae mae base_r2 r2'.split())
def prepare(root,code):
    base=root/'ad-creative'
    out=base/'phase_3_15'
    out.mkdir(exist_ok=True)
    inputs=[base/'phase_3_2'/'Avito_Features_32_20261215_125513_238436Z.zip',base/'phase_3_7'/'Avito_37_20261215_141342_122556Z.zip',base/'phase_3_8'/'Avito_38_20261215_154000_639092Z.zip']
    def read(z,k):return pd.read_csv(z.open(k),dtype={'item_id':str},float_precision='round_trip')
    with zipfile.ZipFile(inputs[0]) as z:
        idx=pd.read_csv(z.open('private/index.csv'),dtype=str,keep_default_na=False)
        meta=json.loads(z.read('metadata.json'))
    assert idx.item_id.is_unique and idx.item_id.ne('').all()
    assert digest(idx.item_id.to_numpy(dtype=str).tobytes())==meta['ids_sha256']
    assert idx.split.value_counts().to_dict()==dict(train=196984,validation=39435,test=41747)
    for k,lo,hi in [('train','2017-03-15','2017-03-24'),('validation','2017-03-25','2017-03-26'),('test','2017-03-27','2017-04-07')]:
        assert idx.loc[idx.split==k,'activation_date'].between(lo,hi).all()
    test=idx.loc[idx.split=='test','item_id'].to_csv(index=False).encode()
    val=idx.loc[idx.split=='validation',['item_id','seller_seen_train','possible_repeat_earlier','exact_earlier']].reset_index(drop=True)
    ids=set(val.item_id)
    sellers=pd.concat([c[c.item_id.isin(ids)] for c in pd.read_csv(root/'train.csv',usecols=['item_id','user_id'],chunksize=75000,dtype=str)])
    val=val.merge(sellers,on='item_id',how='left',validate='one_to_one')
    refs=[]
    with zipfile.ZipFile(inputs[1]) as z:
        for seed in [42,17,73,101,202]:
            a=read(z,f'private/seed_{seed}.csv')
            assert np.array_equal(a.item_id,val.item_id)
            if refs:assert np.array_equal(val.target,a.target)
            else:val['target']=a.target
            refs.append(a[['no_CLIP','always']].to_numpy())
    val[['no_clip','clip']]=np.mean(refs,axis=0)
    with zipfile.ZipFile(inputs[2]) as z:
        a=read(z,'private/validation.csv')
        assert np.array_equal(a.item_id,val.item_id) and np.allclose(val.target,a.target,rtol=0,atol=1e-12)
        assert np.allclose(val[['no_clip','clip']],a[['no_clip','clip']],rtol=0,atol=1e-9)
        val[['fixed','context']]=a[['fixed','context']]
    result=score(val,[('no_clip','clip'),('fixed','context')])
    assert np.allclose(result.iloc[:2][['base_rmse','rmse']],[[.232973,.229700],[.2294215,.228860]],rtol=0,atol=1e-6)
    manifest=dict(plan=digest(protocol.encode()),source=digest(code.encode()),test_ids=digest(test),inputs=[p.name for p in inputs],test_scored=False)
    name=datetime.datetime.now(datetime.timezone.utc).strftime('Avito_315_%Y%m%d_%H%M%S_%fZ.zip')
    tmp=out/(name+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in [('protocol.txt',protocol),('manifest.json',json.dumps(manifest,indent=2)),('private/test_ids.csv',test),('validation.csv',result.to_csv(index=False)),('scoring.py',code)]:z.writestr(k,v)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(out/name)
    print(result.iloc[:2].round(7).to_string(index=False))
    print('Verified',name,manifest['plan'])

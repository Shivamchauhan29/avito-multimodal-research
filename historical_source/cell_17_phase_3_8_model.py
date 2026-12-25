# Phase 3.8 | Train-only stacked regression vs five-seed ensembles
from sklearn.linear_model import LinearRegression
assert len(results37)==5 and len(Bids)==39435
def load38(seed,arm):
    f=C37/(sha(str([Bcfg,seed,True,arm,'v1']).encode())[:20]+'.npz')
    with np.load(f,allow_pickle=False) as a:
        assert np.array_equal(a['ids'],df.item_id[late36].to_numpy(dtype=str))
        return a['pred'].astype(float)
assert all(np.array_equal(o.item_id,Bids) for m,o in results37)
A38=np.column_stack([load38(k,'MTP') for k in seeds37])
B38=np.column_stack([load38(k,'MTPI') for k in seeds37])
def valid38(key):return np.column_stack([o[key].to_numpy() for m,o in results37])
U38,V38=valid38('no_CLIP'),valid38('always')
def stack38():
    a,b,u,v=[x.mean(1) for x in [A38,B38,U38,V38]]
    t=y[late36]
    d=b-a
    w=np.clip(d@(t-a)/(d@d),0,1)
    res={'no_clip':u,'clip':v,'fixed':u+w*(v-u),'adaptive':valid38('after_CLIP_soft').mean(1)}
    lin=LinearRegression().fit(np.c_[a,b],t)
    res['linear']=lin.predict(np.c_[u,v]).clip(0,1)
    opts=dict(n_estimators=120,num_leaves=8,min_child_samples=400,learning_rate=.04,random_state=42,n_jobs=2,verbosity=-1)
    def features(x,z,mask):
        p,q=x.mean(1),z.mean(1)
        return pd.DataFrame(dict(p=p,q=q,gap=q-p,disagree=abs(q-p),sd_p=x.std(1),sd_q=z.std(1),
            words=words35[mask],category=NBC[torch.from_numpy(mask),3].numpy(),price=NBN[torch.from_numpy(mask),1].numpy(),
            area=Q[mask,0]+Q[mask,1],bright=Q[mask,2],contrast=Q[mask,3],edge=Q[mask,4]))
    X0=features(A38,B38,late36)
    X1=features(U38,V38,va)
    for k in ['scores_only','context']:
        cols=list(X0.columns[:6]) if k=='scores_only' else list(X0.columns)
        model=lgb.LGBMRegressor(**opts).fit(X0[cols],t-(a+w*d),categorical_feature=['category'] if k=='context' else [])
        res[k]=(res['fixed']+model.predict(X1[cols])).clip(0,1)
    return pd.DataFrame(res),dict(weight=float(w),coef=lin.coef_.tolist(),intercept=float(lin.intercept_),params=opts)
P38,cfg38=stack38()
assert np.isfinite(P38.to_numpy()).all()
print('Rows',len(P38),'fixed weight',cfg38['weight'])
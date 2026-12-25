# Phase 3.9 | All 16 context subsets. Same five-seed predictions and OOT fitting rows.
import itertools, math
def ablate39():
    a,b,u,v=[x.mean(1) for x in [A38,B38,U38,V38]]
    w=cfg38['weight']
    def features(x,z,mask):
        p,q=x.mean(1),z.mean(1)
        return pd.DataFrame(dict(p=p,q=q,gap=q-p,disagree=abs(q-p),sd_p=x.std(1),sd_q=z.std(1),
            words=words35[mask],category=NBC[torch.from_numpy(mask),3].numpy(),price=NBN[torch.from_numpy(mask),1].numpy(),
            area=Q[mask,0]+Q[mask,1],bright=Q[mask,2],contrast=Q[mask,3],edge=Q[mask,4]))
    X0=features(A38,B38,late36)
    X1=features(U38,V38,va)
    groups={'words':['words'],'category':['category'],'price':['price'],'quality':['area','bright','contrast','edge']}
    core=list(X0.columns[:6])
    residual=y[late36]-(a+w*(b-a))
    def fit(cols):
        reg=lgb.LGBMRegressor(**cfg38['params']).fit(X0[cols],residual,categorical_feature=['category'] if 'category' in cols else [])
        return (u+w*(v-u)+reg.predict(X1[cols])).clip(0,1)
    predictions={}
    label=lambda m:'+'.join(g for i,g in enumerate(groups) if m&(1<<i)) or 'scores'
    for m in range(16):
        cols=core+[c for i,g in enumerate(groups) if m&(1<<i) for c in groups[g]]
        predictions[label(m)]=fit(cols)
    assert np.allclose(predictions[label(0)],P38.scores_only,atol=1e-8)
    assert np.allclose(predictions[label(15)],P38.context,atol=1e-8)
    for key,omit in [('no_explicit_gap',['gap','disagree']),('no_seed_spread',['sd_p','sd_q']),('neither',core[2:])]:
        predictions[key]=fit([c for c in X0 if c not in omit])
    cluster=pd.factorize(Bseller.loc[Bids])[0]
    def metrics(p):
        e=p-y[va]
        r=np.sqrt(np.mean(e**2))
        return r,np.bincount(cluster,weights=(e**2-r*r)/(2*r*len(e))),np.abs(e).mean()
    stats={k:metrics(p) for k,p in predictions.items()}
    def diff(l,h):
        r,f,_=stats[l]
        t,g,_=stats[h]
        return np.r_[r-t,f-g]
    def interval(z):
        half=1.96*np.linalg.norm(z[1:])
        return [z[0],z[0]-half,z[0]+half]
    rows=[]
    for i,k in enumerate(groups):
        j=1<<i
        avg=sum(diff(label(m),label(m+j))/(4*math.comb(3,bin(m).count('1'))) for m in range(16) if not m&j)
        rows.append([k,diff(label(0),label(j))[0],diff(label(15-j),label(15))[0],*interval(avg)])
    effects=pd.DataFrame(rows,columns=['group','add_alone','drop_cost','shapley','low','high'])
    scores=pd.DataFrame([[k,r,mae,*interval(diff(k,label(15)))] for k,(r,f,mae) in stats.items()],columns=['subset','rmse','mae','drop_cost','low','high'])
    assert np.isclose(effects.shapley.sum(),diff(label(0),label(15))[0])
    print(effects.round(7).to_string(index=False))
    print(scores.tail(4).round(7).to_string(index=False))
    print('Lowest observed RMSE',scores.sort_values('rmse').iloc[0].to_dict())
    folder=root/'ad-creative'/'phase_3_9'
    folder.mkdir(exist_ok=True,parents=True)
    name='Avito_39_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=folder/(name+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('scores.csv',scores.to_csv(index=False))
        z.writestr('contributions.csv',effects.to_csv(index=False))
        z.writestr('config.json',json.dumps(dict(ensemble=cfg38,groups=groups,core=core,seeds=seeds37,notes='Residual stack only. Positive means RMSE reduction. Exact group Shapley over four context blocks. Seller cluster pointwise 95% delta intervals conditional on trained predictions. Exploratory validation only.'),indent=2))
        z.writestr('private/validation.csv',pd.DataFrame(predictions).assign(item_id=Bids,target=y[va]).to_csv(index=False))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(folder/name)
    print('Verified',name)
    return effects,scores
effects39,scores39=ablate39()
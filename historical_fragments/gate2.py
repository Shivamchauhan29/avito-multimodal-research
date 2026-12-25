# Fixed comparison and learned routing, exploratory validation only
from sklearn.metrics import roc_auc_score
assert np.array_equal(df.item_id[va],Bpred.item_id)
u36=Bpred.MLP_MTP.to_numpy()
v36=Bpred.MLP_MTPI.to_numpy()
def gate36():
    t=y[late36]
    delta=q36-p36
    constant=np.clip(delta@(t-p36)/(delta@delta),0,1)
    opts=dict(n_estimators=100,num_leaves=8,min_child_samples=600,learning_rate=.04,random_state=42,n_jobs=2,verbosity=-1)
    def data(mask,p,q):
        x=pd.DataFrame(dict(words=words35[mask],category=NBC[torch.from_numpy(mask),3].numpy(),price=NBN[torch.from_numpy(mask),1].numpy(),base=p))
        for i in range(5):x['quality'+str(i)]=Q[mask,i]
        x['category']=pd.Categorical(x.category,categories=range(NBsizes[3]))
        x['full']=q
        x['gap']=q-p
        x['abs_gap']=abs(q-p)
        return x
    a,b=data(late36,p36,q36),data(va,u36,v36)
    improve=(t-p36)**2-(t-q36)**2
    out={'no_CLIP':np.zeros(len(b)),'always':np.ones(len(b)),'fixed':np.full(len(b),constant)}
    prob={}
    for name,columns in [('before_CLIP',a.columns[:-3]),('after_CLIP',a.columns)]:
        A,B=a[columns],b[columns]
        prob[name]=lgb.LGBMClassifier(**opts).fit(A,improve>0).predict_proba(B)[:,1]
        benefit=lgb.LGBMRegressor(**opts).fit(A,improve).predict(B)
        out[name+'_hard']=(benefit>0).astype(float)
        # Minimize squared loss of the blend via weighted regression.
        ok=abs(delta)>1e-6
        fit=lgb.LGBMRegressor(**opts).fit(A.loc[ok],(t-p36)[ok]/delta[ok],sample_weight=delta[ok]**2/np.mean(delta[ok]**2))
        out[name+'_soft']=fit.predict(B).clip(0,1)
    print('Fixed image-model weight',round(constant,5))
    return out,prob,opts
weights36,prob36,opts36=gate36()
def report36():
    yv=y[va]
    ids=pd.factorize(Bseller.loc[Bids])[0]
    win=(yv-v36)**2<(yv-u36)**2
    auc={k:float(roc_auc_score(win,p)) for k,p in prob36.items()}
    print('AUC',auc,'win share',win.mean())
    predictions={k:u36+w*(v36-u36) for k,w in weights36.items()}
    def calc(p):
        e=(p-yv)**2
        r=np.sqrt(e.mean())
        return r,np.bincount(ids,weights=(e-r*r)/(2*r*len(e)))
    metrics={k:calc(p) for k,p in predictions.items()}
    data=[]
    for k,(r,f) in metrics.items():
        row=dict(policy=k,RMSE=r,mean_weight=weights36[k].mean())
        for ref in ['always','fixed']:
            score,h=metrics[ref]
            diff=score-r
            width=1.96*np.linalg.norm(h-f)
            row.update({ref+'_gain':diff,ref+'_low':diff-width,ref+'_high':diff+width})
        data.append(row)
    scores=pd.DataFrame(data)
    print(scores.round(7).to_string(index=False))
    file='Avito_36_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=D36/(file+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('validation.csv',scores.to_csv(index=False))
        z.writestr('config.json',json.dumps(dict(auc=auc,models=Bcfg,gate=opts36,split='base through March 21, gate 22-24, validation 25-26 March 2017 with refit 3.3B models',interval='paired seller-cluster delta method, pointwise 95%, conditional on predictions',win_share=float(win.mean())),indent=2))
        z.writestr('private/outputs.csv',pd.DataFrame(dict(item_id=Bids,target=yv,**predictions,**prob36)).to_csv(index=False))
        z.writestr('private/weights.csv',pd.DataFrame(dict(item_id=Bids,**weights36)).to_csv(index=False))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(D36/file)
    print('Verified',file)
report36()

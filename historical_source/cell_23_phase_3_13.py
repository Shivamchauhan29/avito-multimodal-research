# Phase 3.13 | Outcome-stratified diagnostics, validation only
def audit313():
    from sklearn.metrics import roc_auc_score,average_precision_score
    from scipy.stats import spearmanr
    target=y[va]
    assert np.array_equal(df.item_id[va],Bids) and np.array_equal(target,Bpred.target)
    pos=target>0
    groups={'all':np.ones(len(pos),bool),'zero':~pos,'positive':pos}
    sid=pd.factorize(Bseller.loc[Bids])[0]
    assert min(sid)>=0
    rows=[];ranks=[];controls=[]
    for k in ['no_clip','clip','fixed','context']:
        p=P38[k].to_numpy()
        ranks.append([k,roc_auc_score(pos,p),average_precision_score(pos,p),spearmanr(target[pos],p[pos]).statistic])
    for a,b in [('no_clip','clip'),('fixed','context')]:
        x=P38[a].to_numpy()-target
        z=P38[b].to_numpy()-target
        d=x*x-z*z
        for key,g in groups.items():
            r,s=np.sqrt(np.mean(x[g]**2)),np.sqrt(np.mean(z[g]**2))
            f=((x[g]**2-r*r)/(2*r)-(z[g]**2-s*s)/(2*s))/g.sum()
            h=1.96*np.linalg.norm(np.bincount(sid[g],weights=f))
            rows.append([b,key,int(g.sum()),r,s,r-s,r-s-h,r-s+h,d[g].sum()/len(d),d[g].sum()/d.sum(),x[g].mean(),z[g].mean(),abs(x[g]).mean(),abs(z[g]).mean()])
    for m,o in results37:
        u=o.no_CLIP.to_numpy()
        v=o.always.to_numpy()
        assert np.array_equal(o.item_id,Bids)
        win=abs(target-v)<abs(target-u)
        for key,g in groups.items():
            controls.append([m['seed'],key,roc_auc_score(win[g],(u>v)[g]),np.sqrt(np.mean((target[g]-u[g])**2))-np.sqrt(np.mean((target[g]-v[g])**2))])
    res=pd.DataFrame(rows,columns='model group n base_rmse rmse gain low high mse_contribution fraction base_bias bias base_mae mae'.split())
    rank=pd.DataFrame(ranks,columns='model positive_auc positive_AP positive_spearman'.split())
    ctl=pd.DataFrame(controls,columns='seed group lower_prediction_auc clip_gain'.split())
    print(res.iloc[:,:10].round(6).to_string(index=False))
    print(rank.round(5).to_string(index=False))
    print(ctl.groupby('group').mean().round(5).to_string())
    folder=root/'ad-creative'/'phase_3_13'
    folder.mkdir(parents=True,exist_ok=True)
    name='Avito_313_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=folder/(name+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for key,t in [('errors',res),('rank',rank),('controls',ctl)]:archive.writestr(key+'.csv',t.to_csv(index=False))
        archive.writestr('notes.txt','Validation only. Five-seed ensemble comparisons: clip vs no_clip; context vs fixed. MSE contributions add across outcome strata. Positive AUC and AP rank y>0; Spearman is within positive targets. Controls use individual seeds. Seller-cluster pointwise delta intervals, fixed predictions. Strata are retrospective, unavailable at inference.')
    with zipfile.ZipFile(tmp) as archive:assert archive.testzip() is None
    tmp.replace(folder/name)
    print('Verified',name)
    return res,rank,ctl
errors313,rank313,controls313=audit313()
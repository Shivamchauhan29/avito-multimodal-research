# Uncertainty for the average per-seed improvement on the SAME validation sellers.
def summarize37():
    tbl=pd.DataFrame([m for m,o in results37]).set_index('seed')
    assert list(tbl.index)==seeds37
    seller=pd.factorize(Bseller.loc[Bids])[0]
    assert min(seller)>=0
    effects=[]
    for m,o in results37:
        assert np.array_equal(o.item_id,Bids)
        def influence(k):
            e=(y[va]-o[k].to_numpy())**2
            return (e-m[k]**2)/(2*m[k]*len(e))
        effects.append(influence('fixed')-influence('after_CLIP_soft'))
    se=np.linalg.norm(np.bincount(seller,weights=np.mean(effects,axis=0)))
    delta=tbl.gain.mean()
    info=dict(seeds=seeds37,seed42_reused=True,initialization_and_shuffle_varied=True,router_seed=42,base_config=Bcfg,gate=opts36,models='MTP vs MTPI with squared loss blend fitted on March 22-24. Validation March 25-26. Positive gain favors adaptive.',n=len(seller),sellers=int(max(seller)+1),wins=int((tbl.gain>0).sum()),gain_mean=delta,gain_sd=tbl.gain.std(),interval_method='seller cluster delta, fixed predictions and seeds, exploratory',low=delta-1.96*se,high=delta+1.96*se)
    print(tbl[['always','fixed','after_CLIP_soft','gain']].round(7).to_string())
    print('Means',tbl.mean().round(7).to_dict(),'SD gain',info['gain_sd'],'CI',info['low'],info['high'])
    filename='Avito_37_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=D37/(filename+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps(info,indent=2))
        z.writestr('scores.csv',tbl.to_csv())
        for m,o in results37:z.writestr('private/seed_'+str(m['seed'])+'.csv',o.assign(target=y[va]).to_csv(index=False))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(D37/filename)
    print('Verified',filename)
summarize37()

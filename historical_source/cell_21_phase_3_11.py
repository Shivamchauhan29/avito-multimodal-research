# Phase 3.11 | Train-defined positive price quartiles, same category mix at both ends
def interaction311():
    assert np.array_equal(df.item_id[va],Bids)
    price=pd.to_numeric(df.price,errors='coerce')
    cat=df.category_name.fillna('__missing__')
    pos=price.gt(0)&np.isfinite(price)
    ref=tr&pos
    limits=price[ref].quantile([.25,.5,.75]).to_numpy()
    q=price[ref].groupby(cat[ref]).quantile([.25,.5,.75]).unstack()
    p=price[va].to_numpy()
    c=cat[va].to_numpy()
    good=pos[va].to_numpy()
    cuts=q.reindex(c).to_numpy()
    glob=np.where(good,(p[:,None]>limits).sum(1),-1)
    rel=np.where(good&np.isfinite(cuts).all(1)&(cuts[:,0]<cuts[:,2]),(p[:,None]>cuts).sum(1),-1)
    seller=pd.factorize(Bseller.loc[Bids])[0]
    assert min(seller)>=0
    errors=np.column_stack([(P38[k].to_numpy()-y[va])**2 for k in ['no_clip','clip']])
    wc=words35[va]
    masks={'low_short':(rel==0)&(wc<=6),'low_long':(rel==0)&(wc>28),'high_short':(rel==3)&(wc<=6),'high_long':(rel==3)&(wc>28)}
    counts=pd.DataFrame(masks).groupby(c).sum()
    rows=[]
    for cutoff in (30,10,1):
        selected=counts.loc[counts.min(axis=1)>=cutoff]
        if selected.empty:continue
        totals=pd.Series(c).value_counts().loc[selected.index]
        def save(label,n,z,without=None,with_image=None):
            margin=1.96*np.linalg.norm(z[1:])
            rows.append([cutoff,len(selected),label,n,without,with_image,z[0],z[0]-margin,z[0]+margin])
        G=[]
        for k,mask in masks.items():
            weights=mask*pd.Series(c).map(totals/selected[k]).fillna(0).to_numpy()
            n=np.count_nonzero(weights)
            weights/=weights.sum()
            r=np.sqrt(weights@errors)
            influence=weights[:,None]*(errors-r*r)/(2*r)
            z=np.r_[r[0]-r[1],np.bincount(seller,weights=influence[:,0]-influence[:,1])]
            G.append(z)
            save(k,n,z,*r)
        ls,ll,hs,hl=G
        save('short_gain_low',None,ls-ll)
        save('short_gain_high',None,hs-hl)
        save('interaction',None,(ls-ll)-(hs-hl))
        save('low_short_vs_high_short',None,ls-hs)
        save('low_short_vs_high_long',None,ls-hl)
    report=pd.DataFrame(rows,columns=['min_n','categories','group','n','without','with_clip','gain','low95','high95'])
    assert len(report)>0
    print(report.loc[(report.min_n==report.min_n.max())|(report.group=='interaction')].round(6).to_string(index=False))
    folder=root/'ad-creative'/'phase_3_11'
    folder.mkdir(parents=True,exist_ok=True)
    name='Avito_311_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=folder/(name+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('results.csv',report.to_csv(index=False))
        z.writestr('category_counts.csv',counts.to_csv())
        z.writestr('thresholds.csv',q.to_csv())
        z.writestr('config.json',json.dumps(dict(seeds=seeds37,method='Positive price within category: <=training Q1 or >Q3. Short <=6 words, long >28. Validation category frequencies standardized across all four groups. Primary >=30 per cell, sensitivity 10 and 1. Interaction = (low short - low long) - (high short - high long) in RMSE gain. Exploratory pointwise seller cluster delta intervals conditional on predictions and weights.')))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(folder/name)
    print('Verified',name)
    return report
report311=interaction311()
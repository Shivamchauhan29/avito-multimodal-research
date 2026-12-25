# Phase 3.10 | Train-defined positive price quartiles, same category mix at both ends
def price310():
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
    rows=[]
    def stat(label,wt):
        n=int((wt>0).sum())
        weights=wt/wt.sum()
        r=np.sqrt(weights@errors)
        influence=weights[:,None]*(errors-r*r)/(2*r)
        f=influence[:,0]-influence[:,1]
        effect=r[0]-r[1]
        margin=1.96*np.linalg.norm(np.bincount(seller,weights=f))
        rows.append([label,n,*r,effect,effect-margin,effect+margin])
        return effect,f
    def contrast(label,a,b):
        d=a[0]-b[0]
        margin=1.96*np.linalg.norm(np.bincount(seller,weights=a[1]-b[1]))
        rows.append([label,0,np.nan,np.nan,d,d-margin,d+margin])
    raw=[stat('Q'+str(i+1),glob==i) for i in range(4)]
    contrast('raw high-low',raw[3],raw[0])
    for name,mask in [('zero',p==0),('missing',~np.isfinite(p))]:
        if mask.any():stat(name,mask)
    ctl=pd.crosstab(pd.Series(c),pd.Series(rel)).reindex(columns=[0,3],fill_value=0)
    ctl=ctl.loc[ctl.min(axis=1)>=30]
    assert len(ctl)>0
    counts=pd.Series(c).value_counts().loc[ctl.index]
    def std(i):
        return stat('matched Q'+str(i+1),(rel==i)*pd.Series(c).map(counts/ctl[i]).fillna(0).to_numpy())
    low,high=std(0),std(3)
    contrast('matched high-low',high,low)
    results=pd.DataFrame(rows,columns=['group','n','without','with','gain','low95','high95'])
    print('Thresholds',limits,'eligible categories',len(ctl))
    print(results.round(6).to_string(index=False))
    dest=root/'ad-creative'/'phase_3_10'
    dest.mkdir(parents=True,exist_ok=True)
    name='Avito_Price_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=dest/(name+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('results.csv',results.to_csv(index=False))
        z.writestr('category_thresholds.csv',q.rename(columns={.25:'p25',.5:'p50',.75:'p75'}).join(ctl.rename(columns={0:'low_n',3:'high_n'})).join(counts.rename('weight_count')).to_csv())
        z.writestr('config.json',json.dumps(dict(thresholds=limits.tolist(),seeds=seeds37,method='Exploratory validation. Five-seed MTP minus MTPI RMSE. Positive training-price quartiles, ties to lower group. Category-standardized comparison uses identical validation category weights with >=30 listings at each end. Pointwise 95% seller-cluster delta intervals conditional on fitted models and weights.')))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(dest/name)
    print('Verified',name)
    return results
price_results310=price310()
# Seller-cluster intervals on the five-seed ensemble, validation only
def summary38():
    D=root/'ad-creative'/'phase_3_8'
    D.mkdir(parents=True,exist_ok=True)
    seller=pd.factorize(Bseller.loc[Bids])[0]
    target=y[va]
    masks=dict(all=np.ones(len(target),bool),unseen=Bpred.seller_seen_train.eq('False').to_numpy(),exclude_possible=Bpred.possible_repeat_earlier.eq('False').to_numpy(),short=words35[va]<=6,long=words35[va]>28)
    gap=abs(P38['clip']-P38.no_clip).to_numpy()
    cutoff=np.quantile(abs(A38.mean(1)-B38.mean(1)),.9)
    masks.update(high_gap=gap>=cutoff,other=gap<cutoff)
    rows=[]
    for g,mask in masks.items():
        assert mask.any()
        def metric(k):
            e=P38[k].to_numpy()[mask]-target[mask]
            r=np.sqrt(np.mean(e**2))
            return r,np.bincount(seller[mask],weights=(e**2-r*r)/(2*r*len(e))),np.abs(e).mean(),e.mean()
        for k in P38:
            r,h,mae,bias=metric(k)
            row=dict(group=g,n=int(mask.sum()),model=k,rmse=r,mae=mae,bias=bias)
            for ref in ['fixed','adaptive','linear','scores_only','no_clip']:
                a,b,_,_=metric(ref)
                w=1.96*np.linalg.norm(h-b)
                row[ref+'_gain']=a-r
                row[ref+'_low']=a-r-w
                row[ref+'_high']=a-r+w
            rows.append(row)
    table=pd.DataFrame(rows)
    print(table.loc[table.group=='all',['model','rmse','mae','fixed_gain','fixed_low','fixed_high']].round(7).to_string(index=False))
    print(table.loc[table.model=='context',['group','n','adaptive_gain','adaptive_low','adaptive_high','scores_only_gain','scores_only_low','scores_only_high']].round(6).to_string(index=False))
    print('Image gain',table.loc[table.model=='clip',['group','no_clip_gain']].round(6).to_string(index=False))
    name='Avito_38_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=D/(name+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('metrics.csv',table.to_csv(index=False))
        z.writestr('config.json',json.dumps(dict(config=cfg38,base=Bcfg,seeds=seeds37,gap_threshold=float(cutoff),interval='pointwise exploratory 95% seller-cluster delta method, fixed ensemble',split='train gate Mar 22-24, validation Mar 25-26',short_max=6,long_above=28),indent=2))
        z.writestr('private/validation.csv',P38.assign(item_id=Bids,target=target,gap=gap,words=words35[va]).to_csv(index=False))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(D/name)
    print('Verified',name)
    return table
table38=summary38()
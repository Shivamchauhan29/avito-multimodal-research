# 3.17 Post-hoc CLIP-only swaps. Original weights, no retuning.
def Rswap():
    import types
    with zipfile.ZipFile(Ffinal) as z:
        v=pd.read_csv(z.open('private/scored_predictions.csv'),dtype={'item_id':str,'user_id':str},float_precision='round_trip')
    with zipfile.ZipFile(Path('/content')/Fman['inputs'][0]) as z:
        ix=pd.read_csv(z.open('private/index.csv'),dtype=str,keep_default_na=False)
    h=ix[ix.split=='test'].reset_index(drop=True)
    assert v.item_id.equals(h.item_id) and np.array_equal(v.item_id,Fdata.item_id)
    good=v['clip'].values
    target=v.target.values
    d=Fdata.reset_index(drop=True).copy()
    price=pd.to_numeric(d.price,errors='coerce')
    cut=pd.to_numeric(df.loc[tr,'price'],errors='coerce').quantile([.2,.4,.6,.8])
    d['bin']=np.where(price.isna(),-1,np.searchsorted(cut,price))
    pools=[p for p in d.groupby(['category_name','image_top_1','bin']).indices.values() if len(p)>1]
    users=v.user_id.values
    hashes=h.sha256.values
    nets=[]
    for seed in Fseeds:
        net=BNet('MTPI')
        net.load_state_dict(torch.load(Fcp/f'{seed}_MTPI.pt',map_location='cpu',weights_only=True))
        nets.append(net.eval())
    def predict(ids,donors):
        env=dict(BNet.forward.__globals__)
        env.update({k:x[torch.as_tensor(donors if k=='BI' else ids)] for k,x in zip(['BC','BN','BT','BI','BQ'],Ffeatureset)})
        fun=types.FunctionType(BNet.forward.__code__,env)
        with torch.inference_mode():
            return np.mean([torch.cat([fun(net,j) for j in torch.arange(len(ids)).split(1024)]).numpy().astype(float) for net in nets],axis=0)
    a=np.arange(len(v))
    assert np.max(np.abs(predict(a,a)-good))<1e-6
    rows=[]
    for seed in range(42,52):
        rng=np.random.default_rng(seed)
        donor=a.copy()
        for p in pools:
            perm=rng.permutation(p)
            for i,j in zip(perm[::2],perm[1::2]):
                if users[i]!=users[j] and hashes[i]!=hashes[j]:
                    donor[i],donor[j]=j,i
        use=a[donor!=a]
        fake=predict(use,donor[use])
        right=np.mean((target[use]-good[use])**2)**.5
        wrong=np.mean((target[use]-fake)**2)**.5
        rows.append([seed,len(use),right,wrong,wrong-right])
    swaps=pd.DataFrame(rows,columns=['seed','matched','right','wrong','penalty'])
    swaps.to_csv(Rout/'swaps.csv',index=False)
    print('SWAP317',swaps.mean().round(7).to_dict(),swaps.penalty.min(),swaps.penalty.max())
    print('OLD317',Fresults.iloc[:4,:8].round(6).to_string(index=False))
    return swaps
print('INVENTORY317',[p.name for p in Rbase.parent.iterdir() if p.suffix.lower() in ('.zip','.7z','.rar') or p.is_dir()], [p.name for p in Rbase.iterdir() if p.is_dir() and not p.name.startswith('phase')])
Rswaps=Rswap()
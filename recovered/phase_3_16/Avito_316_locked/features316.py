# 3.16B | Construct holdout inputs with training transformations only
def Ffeatures():
    import shutil
    local=Path('/content')/Fman['inputs'][0]
    if not local.exists():shutil.copyfile(Fbase/'phase_3_2'/local.name,local)
    with zipfile.ZipFile(local) as z:
        idx=pd.read_csv(z.open('private/index.csv'),dtype=str,keep_default_na=False)
        metadata=json.loads(z.read('metadata.json'))
        ids=idx.item_id.to_numpy(dtype=str)
        assert Fhash(ids.tobytes())==metadata['ids_sha256'] and idx.item_id.is_unique
        keep=idx.split.eq('test').to_numpy()
        test=idx.loc[keep].reset_index(drop=True)
        assert len(test)==41747 and test.item_id.to_csv(index=False).encode()==Fids
        assert np.array_equal(idx.item_id[~keep],df.item_id)
        vectors=[]
        for k,width in [('text',384),('image',512)]:
            v=np.empty((len(test),width),np.float32)
            q=np.empty((len(test),5),np.float32)
            start=0
            for i in range(0,len(idx),metadata['chunk']):
                mask=keep[i:i+metadata['chunk']]
                end=start+int(mask.sum())
                with np.load(io.BytesIO(z.read(f'private/{k}_{i:07d}.npz')),allow_pickle=False) as arr:
                    assert np.array_equal(arr['item_id'],ids[i:i+len(mask)])
                    v[start:end]=arr['features'][mask]
                    if k=='image':q[start:end]=arr['quality'][mask]
                start=end
            assert start==len(test) and np.allclose(np.linalg.norm(v,axis=1),1,atol=.002)
            vectors.append(torch.from_numpy(v))
    assert np.isfinite(q).all()
    fields=['item_id','user_id','image','activation_date','description','price','item_seq_number','image_top_1']+cats
    chunks=[]
    for part in pd.read_csv(Fbase.parent/'train.csv',usecols=fields,dtype=str,chunksize=50000):
        part['words']=part.pop('description').fillna('').str.split().str.len()
        chunks.append(part.loc[part.item_id.isin(test.item_id)].copy())
    # Read development word counts separately only if absent in the session.
    data=pd.concat(chunks).set_index('item_id',verify_integrity=True).loc[test.item_id].reset_index()
    assert data.user_id.notna().all() and np.array_equal(data.image,test.image) and np.array_equal(data.activation_date,test.activation_date)
    test['user_id']=data.user_id
    flags=['seller_seen_train','possible_repeat_earlier','exact_earlier']
    assert test[flags].isin(['True','False']).all().all()
    indices=[]
    for col in cats+['image_top_1']:
        levels=pd.Index(pd.unique(df[col].fillna('__missing__')[tr]))
        indices.append(levels.get_indexer(data[col].fillna('__missing__'))+1)
    raw=[];new=[]
    for k in ['price','item_seq_number']:
        x=pd.to_numeric(df[k],errors='coerce')
        t=pd.to_numeric(data[k],errors='coerce')
        median=x[tr].median()
        raw.extend([x.isna().astype('int8'),np.log1p(x.fillna(median).clip(lower=0))])
        new.extend([t.isna().astype('int8'),np.log1p(t.fillna(median).clip(lower=0))])
    scaleN=StandardScaler().fit(np.column_stack(raw)[tr])
    assert np.allclose(scaleN.transform(np.column_stack(raw)),BN.numpy(),atol=1e-5)
    numeric=scaleN.transform(np.column_stack(new)).astype('float32')
    qnorm=StandardScaler().fit(Q[tr]).transform(q).astype('float32')
    features=(torch.tensor(np.stack(indices,1),dtype=torch.long),torch.from_numpy(numeric),*vectors,torch.from_numpy(qnorm))
    assert all(torch.isfinite(t).all() for t in features)
    return test[['item_id','user_id']+flags].copy(),features,data,q
Ftest,Ffeatureset,Fdata,Fq=Ffeatures()
def Finfer():
    import copy,types
    # Give the unchanged forward method a separate input namespace.
    env=dict(BNet.forward.__globals__)
    env.update(dict(zip(['BC','BN','BT','BI','BQ'],Ffeatureset)))
    forward=types.FunctionType(BNet.forward.__code__,env)
    result={}
    for arm in ['MTP','MTPI']:
        preds=[]
        for seed in Fseeds:
            net=BNet(arm)
            net.load_state_dict(torch.load(Fcp/f'{seed}_{arm}.pt',map_location='cpu',weights_only=True))
            net.eval()
            j=torch.arange(len(Ftest))
            with torch.inference_mode():
                pred=torch.cat([forward(net,x) for x in j.split(1024)]).numpy().astype(float)
            assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=1))
            preds.append(pred)
        result[arm]=np.column_stack(preds)
    return result
assert len(Fdiff)==10 and max(Fdiff.values())<1e-6
Foutputs=Finfer()
Ftest['no_clip']=Foutputs['MTP'].mean(1)
Ftest['clip']=Foutputs['MTPI'].mean(1)
print('Primary predictions ready',len(Ftest))

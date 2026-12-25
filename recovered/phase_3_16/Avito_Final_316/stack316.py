# Secondary comparison. The calibration sample is strictly within the original training period.
import lightgbm as lgb
def Fstack():
    late=tr&(df.activation_date>='2017-03-22').to_numpy()
    early=tr&~late
    def cached(seed,arm):
        key=Fhash(str([Bcfg,seed,True,arm,'v1']).encode())[:20]
        with np.load(Fbase/'phase_3_7'/'checkpoints'/(key+'.npz'),allow_pickle=False) as f:
            assert np.array_equal(f['ids'],df.item_id[late].to_numpy(dtype=str))
            return f['pred'].astype(float)
    A,B=[np.column_stack([cached(k,arm) for k in Fseeds]) for arm in ['MTP','MTPI']]
    with zipfile.ZipFile(Fbase/'phase_3_7'/Fman['inputs'][1]) as z:
        preds=[pd.read_csv(z.open(f'private/seed_{k}.csv'),float_precision='round_trip') for k in Fseeds]
    U,V=[np.column_stack([t[k].to_numpy() for t in preds]) for k in ['no_CLIP','always']]
    with zipfile.ZipFile(Fbase/'phase_3_8'/Fman['inputs'][2]) as z:
        ref=pd.read_csv(z.open('private/validation.csv'),dtype={'item_id':str},float_precision='round_trip')
        assert np.array_equal(ref.item_id,df.item_id[va])
    a,b=A.mean(1),B.mean(1)
    d=b-a
    w=np.clip(d@(y[late]-a)/(d@d),0,1)
    need=set(df.item_id)
    def words():
        for c in pd.read_csv(Fbase.parent/'train.csv',usecols=['item_id','description'],dtype=str,chunksize=50000):
            c=c.loc[c.item_id.isin(need)]
            yield c.set_index('item_id').description.fillna('').str.split().str.len()
    lengths=pd.concat(words()).loc[df.item_id].to_numpy()
    levels=pd.Index(pd.unique(df.category_name.fillna('__missing__')[early]))
    price=pd.to_numeric(df.price,errors='coerce')
    median=price[early].median()
    price_scale=StandardScaler().fit(np.log1p(price[early].fillna(median).clip(lower=0)).to_numpy()[:,None])
    def features(x,z,frame,q,wc):
        p,h=x.mean(1),z.mean(1)
        cat=levels.get_indexer(frame.category_name.fillna('__missing__'))+1
        pr=np.log1p(pd.to_numeric(frame.price,errors='coerce').fillna(median).clip(lower=0))
        scaled=price_scale.transform(pr.to_numpy()[:,None]).flatten().astype('float32')
        return pd.DataFrame(dict(p=p,q=h,gap=h-p,disagree=abs(h-p),sd_p=x.std(1),sd_q=z.std(1),words=wc,category=cat,price=scaled,area=q[:,0]+q[:,1],bright=q[:,2],contrast=q[:,3],edge=q[:,4]))
    train=features(A,B,df[late],Q[late],lengths[late])
    valid=features(U,V,df[va],Q[va],lengths[va])
    hold=features(Foutputs['MTP'],Foutputs['MTPI'],Fdata,Fq,Fdata.words.to_numpy())
    opts=dict(n_estimators=120,num_leaves=8,min_child_samples=400,learning_rate=.04,random_state=42,n_jobs=2,verbosity=-1)
    model=lgb.LGBMRegressor(**opts).fit(train,y[late]-(a+w*d),categorical_feature=['category'])
    def estimate(x):
        fixed=x.p.to_numpy()+w*x.gap.to_numpy()
        return np.column_stack([fixed,(fixed+model.predict(x)).clip(0,1)])
    diff=np.max(abs(estimate(valid)-ref[['fixed','context']].to_numpy()))
    print('Stack validation max difference',diff)
    assert diff<1e-6
    return estimate(hold),dict(weight=float(w),params=opts,max_error=float(diff))
Fsecondary,Fdetails=Fstack()
Ftest[['fixed','context']]=Fsecondary
print('Secondary predictions ready')

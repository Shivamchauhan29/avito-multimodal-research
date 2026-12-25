# 3.17 Exploratory rolling-origin robustness. Development rows only.
import datetime as Rdt
Rout=Rbase/'phase_3_17'/Rdt.datetime.now(Rdt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
Rout.mkdir(parents=True)
def Rfold(day,seed=42):
    tr=df.activation_date.lt(f'2017-03-{day}').to_numpy()
    va=df.activation_date.between(f'2017-03-{day}',f'2017-03-{day+1}').to_numpy()
    assert df.activation_date[tr].max()<df.activation_date[va].min()
    nums=['price','item_seq_number']
    X=df[cats].fillna('__missing__').copy()
    for c in nums:
        x=pd.to_numeric(df[c],errors='coerce')
        X[c+'_missing']=x.isna().astype('int8')
        X[c]=np.log1p(x.fillna(x[tr].median()).clip(lower=0))
    def scale(a):return StandardScaler().fit(a[tr]).transform(a).astype('float32')
    quality=scale(Q)
    Bcfg=dict(source=source.name,versions=[torch.__version__,lgb.__version__],version=1,seed=42,epochs=8,batch=1024,lr=.001,dropout=.25,
              LGBM=dict(n_estimators=500,learning_rate=.05,num_leaves=31,min_child_samples=50,n_jobs=2,random_state=42,verbosity=-1),
              train=int(tr.sum()),validation=int(va.sum()),cats=cats,features='M=train categories, log price and sequence with flags; T=MiniLM; I=CLIP; P=top image category and five quality features')
    torch.set_num_threads(2)
    def Bprepare():
        indices=[]
        sizes=[]
        for c in cats+['image_top_1']:
            x=df[c].fillna('__missing__')
            levels=pd.Index(pd.unique(x[tr]))
            indices.append(levels.get_indexer(x)+1)
            sizes.append(len(levels)+1)
        numeric=scale(X.drop(columns=cats).to_numpy())
        return (torch.tensor(np.stack(indices,1),dtype=torch.long),sizes,
                torch.from_numpy(numeric),torch.from_numpy(T),torch.from_numpy(I),torch.from_numpy(quality))
    BC,Bsizes,BN,BT,BI,BQ=Bprepare()
    By=torch.tensor(y,dtype=torch.float32)
    Btrain=torch.from_numpy(np.flatnonzero(tr))
    Bval=torch.from_numpy(np.flatnonzero(va))
    class BNet(nn.Module):
        def __init__(self,arm):
            super().__init__()
            self.arm=arm
            self.emb=nn.ModuleList([nn.Embedding(n,8,padding_idx=0) for n in Bsizes])
            self.head=nn.Sequential(nn.Linear(8*len(Bsizes)+BN.shape[1]+384+512+5,128),nn.ReLU(),
                nn.Dropout(Bcfg['dropout']),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1),nn.Sigmoid())
        def forward(self,j):
            c=BC[j]
            vec=[e(c[:,k]) if ('M' if k<len(cats) else 'P') in self.arm else BN.new_zeros((len(j),8)) for k,e in enumerate(self.emb)]
            for key,x,factor in [('M',BN,1),('T',BT,384**.5),('I',BI,512**.5),('P',BQ,1)]:
                vec.append(x[j]*factor if key in self.arm else BN.new_zeros((len(j),x.shape[1])))
            return self.head(torch.cat(vec,1)).flatten()
    result=pd.DataFrame(dict(item_id=df.item_id[va],date=df.activation_date[va],target=y[va]))
    for arm in ['MTP','MTPI']:
        torch.manual_seed(seed)
        rng=torch.Generator().manual_seed(seed)
        net=BNet(arm)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        for epoch in range(8):
            net.train()
            for j in Btrain[torch.randperm(len(Btrain),generator=rng)].split(1024):
                opt.zero_grad(set_to_none=True)
                loss=(net(j)-By[j]).square().mean()
                loss.backward()
                opt.step()
        net.eval()
        with torch.inference_mode():
            result[arm]=torch.cat([net(j) for j in Bval.split(1024)]).numpy()
        if day==25:
            assert np.max(np.abs(result[arm].values-Bpred['MLP_'+arm].values))<1e-5 if 'Bpred' in globals() and 'MLP_'+arm in Bpred else True
    result.to_csv(Rout/f'private_fold_{day}.csv',index=False)
    return result
def Rreport(v):
    return [round(float(((w.MTP-w.target)**2).mean()**.5-((w.MTPI-w.target)**2).mean()**.5),6) for w in (v,v[v.target==0],v[v.target>0])]
Rfolds={}
print('ROLL317',len(df),len(T),len(I),len(Q),flush=True)
for Rday in [19,21,23,25]:
    Rfolds[Rday]=Rfold(Rday)
    print('ROLL317',Rday,len(Rfolds[Rday]),Rreport(Rfolds[Rday]),flush=True)
print('ROLL317 done')
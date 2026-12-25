import shutil
from pathlib import Path
import pandas as pd,numpy as np,torch,io,datetime,hashlib,json,zipfile,sys,subprocess
from torch import nn
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
root=Path('/content/drive/MyDrive/avito')
stage=root/'ad-creative'/'phase_3_16'
stage.mkdir(exist_ok=True,parents=True)
source=stage.parent/'phase_3_2'/'Avito_Features_32_20261215_125513_238436Z.zip'
local=Path('/content')/source.name
if not local.exists() or local.stat().st_size!=source.stat().st_size: shutil.copyfile(source,local)
sha=lambda x:hashlib.sha256(x).hexdigest()
with zipfile.ZipFile(local) as z:
    meta=json.loads(z.read('metadata.json'))
    idx=pd.read_csv(z.open('private/index.csv'),dtype=str,keep_default_na=False)
    allids=idx.item_id.to_numpy(dtype=str)
    assert sha(allids.tobytes())==meta['ids_sha256'] and idx.item_id.is_unique
    assert idx.split.value_counts().to_dict()=={'train':196984,'validation':39435,'test':41747}
    keep=idx.split.isin(['train','validation']).to_numpy()
    dev=idx.loc[keep].reset_index(drop=True)
    step=meta['chunk']
    def read_block(k,width):
        out=np.empty((len(dev),width),np.float32)
        q=np.empty((len(dev),5),np.float32) if k=='image' else None
        j=0
        for i in range(0,len(idx),step):
            mask=keep[i:i+step]
            n=int(mask.sum())
            with np.load(io.BytesIO(z.read(f'private/{k}_{i:07d}.npz')),allow_pickle=False) as f:
                assert np.array_equal(f['item_id'],allids[i:i+step])
                out[j:j+n]=f['features'][mask]
                if q is not None:q[j:j+n]=f['quality'][mask]
            j+=n
        assert j==len(dev) and np.isfinite(out).all()
        assert np.allclose(np.linalg.norm(out,axis=1),1,atol=.002)
        return out,q
    T,_=read_block('text',384)
    I,Q=read_block('image',512)
del idx,allids,keep
csv=root/'train.csv'
def stamp(p):return [p.stat().st_size,p.stat().st_mtime_ns]
assert sha(str([stamp(root/'train_jpg.zip'),stamp(csv),5000,'v1']).encode())[:16]==meta['key']
cats=['region','city','parent_category_name','category_name','param_1','param_2','param_3','user_type']
cols=['item_id','image','activation_date','price','item_seq_number','image_top_1','deal_probability']+cats
parts=[]
wanted=set(dev.item_id)
for block in pd.read_csv(csv,usecols=cols,dtype=str,chunksize=60000):
    parts.append(block.loc[block.item_id.isin(wanted)].copy())
df=pd.concat(parts).set_index('item_id',verify_integrity=True).loc[dev.item_id].reset_index()
del block,parts,wanted
assert np.array_equal(df.image,dev.image) and np.array_equal(df.activation_date,dev.activation_date)
tr=dev.split.eq('train').to_numpy()
va=~tr
assert df.activation_date[tr].max()<'2017-03-25' and df.activation_date[va].between('2017-03-25','2017-03-26').all()
y=df.pop('deal_probability').astype(float).to_numpy()
assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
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

import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from scipy.sparse import hstack,csr_matrix
from threadpoolctl import threadpool_limits
threadpool_limits(2)
def metrics(label,y,p,g,fold):
 rows=[]
 for key,mask in [('all',y>=0),('zero',y==0),('positive',y==1)]+[('fold'+str(i),fold==i) for i in range(5)]:
  a,b=p[mask].T
  z=y[mask]
  ids=pd.factorize(g[mask])[0]
  delta=(a-z)**2-(b-z)**2
  influence=np.bincount(ids,weights=(delta-delta.mean())/len(delta))
  half=1.96*np.linalg.norm(influence)
  auc=lambda v:roc_auc_score(z,v) if len(set(z))==2 else np.nan
  rows.append([label,key,len(z),len(set(ids)),np.mean((a-z)**2),np.mean((b-z)**2),delta.mean(),delta.mean()-half,delta.mean()+half,auc(a),auc(b)])
 return pd.DataFrame(rows,columns='sample group n clusters base_brier clip_brier gain low95 high95 base_auc clip_auc'.split())
def experiment(label,d,y,g,Xnum,cat,txt,vis,match):
 n=len(d);p=np.full((n,2),np.nan);fold=np.full(n,-1)
 penalties=[]
 for k,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(d,y,g)):
  assert not set(g[a])&set(g[b])
  assert len(np.unique(y[a]))==2
  fold[b]=k
  enc=OneHotEncoder(handle_unknown='ignore').fit(cat.iloc[a])
  num=StandardScaler().fit(Xnum[a]).transform(Xnum)
  base=hstack([enc.transform(cat),num,txt],format='csr')
  for j,x in enumerate([base,hstack([base,vis],format='csr')]):
   model=LogisticRegression(C=1,max_iter=1500,tol=1e-6).fit(x[a],y[a])
   assert model.n_iter_[0]<1500
   p[b,j]=model.predict_proba(x[b])[:,1]
  contribution=vis@model.coef_[0,-vis.shape[1]:]
  logits=model.decision_function(x[b])
  pools=list(match.iloc[b].groupby(list(match.columns),dropna=False).indices.values())
  for seed in range(42,52):
   rng=np.random.default_rng(1000*k+seed)
   ix=np.arange(len(b))
   for pool in pools:
    perm=rng.permutation(pool)
    for u,v in zip(perm[::2],perm[1::2]):
     if g[b[u]]!=g[b[v]]: ix[u],ix[v]=v,u
   m=ix!=np.arange(len(ix))
   fake=expit(logits-contribution[b]+contribution[b[ix]])
   assert np.allclose(fake[~m],p[b[~m],1])
   penalties.append([seed,m.sum(),np.sum((fake[m]-y[b[m]])**2),np.sum((p[b[m],1]-y[b[m]])**2)])
 assert np.isfinite(p).all() and (fold>=0).all()
 r=metrics(label,y,p,g,fold)
 s=pd.DataFrame(penalties,columns=['seed','matched','wrong','right']).groupby('seed').sum()
 s[['wrong','right']]=s[['wrong','right']].div(s.matched,axis=0)
 s['penalty']=s.wrong-s.right
 print(r.round(7).to_string(index=False),s.agg(['min','mean','max']).round(7),sep='\n')
 r.to_csv(label+'_results.csv',index=False)
 s.to_csv(label+'_swaps.csv')
 return r
if __name__=='__main__':
 data=pd.read_parquet('full.parquet')
 ids=data['Pet Image'].str.slice(7,16).to_numpy(str)
 v=np.load('full.npz'); t=np.load('lang.npz')
 assert np.array_equal(ids,v['ids']) and np.array_equal(ids,t['ids'])
 meta=pd.read_csv('orig.csv',dtype={'PetID':str}).set_index('PetID',verify_integrity=True).loc[ids].reset_index()
 assert np.array_equal(meta.AdoptionSpeed.map(dict(enumerate(['Same Day','1-7 Days','8-30 Days','31-90 Days','Not adopted in 100 days']))),data.AdoptionSpeed)
 assert meta.RescuerID.notna().all()
 keep=~pd.Series(v['h']).duplicated().to_numpy()
 d=data.loc[keep].reset_index(drop=True)
 y=(d.AdoptionSpeed!='Not adopted in 100 days').to_numpy(int)
 g=meta.RescuerID.to_numpy()[keep]
 print('unique photos, rescuers, adopted',len(d),len(set(g)),y.sum())
 num=np.column_stack([np.log1p(d[['Quantity','Fee','VideoAmt','PhotoAmt']]),v['q'][keep]])
 cat=d['Type Breed1 Breed2 Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed Sterilized Health State'.split()].astype(str)
 match=d[['Type','Breed1','Gender']].copy()
 match['fee']=d.Fee>0
 experiment('PetFinder',d,y,g,num,cat,t['E'][keep],v['e'][keep],match)
 clean=d.Description.fillna('').str.strip().str.casefold()
 shared=pd.Series(g).groupby(clean).transform('nunique').gt(1) & clean.ne('')
 u=~shared.to_numpy()
 experiment('PetFinder_no_shared_text',d.loc[u].reset_index(drop=True),y[u],g[u],num[u],cat.loc[u].reset_index(drop=True),t['E'][keep][u],v['e'][keep][u],match.loc[u].reset_index(drop=True))

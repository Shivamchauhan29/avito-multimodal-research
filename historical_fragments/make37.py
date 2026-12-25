from pathlib import Path
s=Path('gate2.py').read_text().split('def gate36():')[1].split('weights36,prob36,opts36=')[0]
p="""# Phase 3.7 | Five paired initialization seeds, same validation sellers.
from sklearn.metrics import roc_auc_score
D37=root/'ad-creative'/'phase_3_7'
C37=D37/'checkpoints'
C37.mkdir(parents=True,exist_ok=True)
seeds37=[42,17,73,101,202]
assert Bcfg['seed']==42 and np.array_equal(Bpred.item_id,df.item_id[va])
def route37(p36,q36,u36,v36):"""+s+"""
def experiment37(seed):
    def predict(early,arm):
        rows=late36 if early else va
        ids=df.item_id[rows].to_numpy(dtype=str)
        dest=C37/(sha(str([Bcfg,seed,early,arm,'v1']).encode())[:20]+'.npz')
        if not dest.exists():
            if seed==42:
                a=(p36 if arm=='MTP' else q36) if early else Bpred['MLP_'+arm].to_numpy()
            else:
                original=Bcfg['seed']
                try:
                    Bcfg['seed']=seed
                    a=(Nmlp if early else Bmlp)(arm)
                finally:
                    Bcfg['seed']=original
            assert np.isfinite(a).all() and len(a)==len(ids)
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez(f,ids=ids,pred=a)
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as f:
            assert np.array_equal(ids,f['ids'])
            return f['pred'].astype(float)
    print('Starting seed',seed,flush=True)
    p,q,u,v=[predict(e,k) for e in [True,False] for k in ['MTP','MTPI']]
    w,prob,_=route37(p,q,u,v)
    out=pd.DataFrame({k:u+val*(v-u) for k,val in w.items()})
    wins=(y[va]-v)**2<(y[va]-u)**2
    m={k:float(np.sqrt(np.mean((y[va]-out[k])**2))) for k in out}
    m.update(seed=seed,gain=m['fixed']-m['after_CLIP_soft'],auc_before=roc_auc_score(wins,prob['before_CLIP']),auc_after=roc_auc_score(wins,prob['after_CLIP']))
    if seed==42:assert abs(m['after_CLIP_soft']-.230936)<1e-6 and abs(m['fixed']-.231216)<1e-6
    print('Verified seed',seed,'gain',round(m['gain'],7),flush=True)
    out.insert(0,'item_id',Bids)
    return m,out
results37=[experiment37(seed) for seed in seeds37]
"""
Path('r37.py').write_text(p)

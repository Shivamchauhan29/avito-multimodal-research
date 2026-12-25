# Phase 3.14 | Soft hurdle model, same MTPI inputs as direct regression
Hdir=root/'ad-creative'/'phase_3_14'
Hcp=Hdir/'checkpoints'
Hcp.mkdir(parents=True,exist_ok=True)
assert len(seeds37)==5 and np.array_equal(Bids,df.item_id[va])
assert torch.equal(Btrain,torch.from_numpy(np.flatnonzero(tr)))
assert torch.equal(Bval,torch.from_numpy(np.flatnonzero(va)))
assert np.allclose(By.numpy(),y) and np.all((y>=0)&(y<=1))
def hurdle314(seed,stage):
    key=sha(str([Bcfg,seed,stage,'hurdle_MTPI_1']).encode())[:20]
    dest=Hcp/(key+'.npz')
    if not dest.exists():
        torch.manual_seed(seed)
        rng=torch.Generator().manual_seed(seed)
        net=BNet('MTPI')
        opt=torch.optim.AdamW(net.parameters(),lr=Bcfg['lr'],weight_decay=.01)
        rows=Btrain if stage=='occurrence' else Btrain[By[Btrain]>0]
        print(seed,stage,len(rows),flush=True)
        for epoch in range(Bcfg['epochs']):
            net.train()
            for j in rows[torch.randperm(len(rows),generator=rng)].split(Bcfg['batch']):
                opt.zero_grad(set_to_none=True)
                p=net(j)
                loss=torch.nn.functional.binary_cross_entropy(p,(By[j]>0).float()) if stage=='occurrence' else (p-By[j]).square().mean()
                loss.backward()
                opt.step()
            if epoch==3:print('4 epochs',flush=True)
        net.eval()
        with torch.inference_mode():pred_h=torch.cat([net(j) for j in Bval.split(1024)]).numpy()
        assert np.isfinite(pred_h).all()
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez(f,ids=Bids,p=pred_h)
        tmp.replace(dest)
    with np.load(dest,allow_pickle=False) as f:
        assert np.array_equal(f['ids'],Bids)
        out=f['p'].astype(float)
        assert out.shape==(len(Bids),) and np.all((out>=0)&(out<=1))
        return out
def train314():
    pairs=[]
    for seed,(m,o) in zip(seeds37,results37):
        assert m['seed']==seed and np.array_equal(o.item_id,Bids)
        a=hurdle314(seed,'occurrence')
        b=hurdle314(seed,'magnitude')
        direct=o.always.to_numpy()
        print('Verified',seed,'direct / hurdle RMSE',*[round(float(np.sqrt(np.mean((y[va]-p)**2))),6) for p in (direct,a*b)],flush=True)
        pairs.append((direct,a,b))
    return pairs
pairs314=train314()
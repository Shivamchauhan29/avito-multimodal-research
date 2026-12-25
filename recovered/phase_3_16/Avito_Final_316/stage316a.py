# 3.16A | Refit frozen networks. Only validation predictions are checked here.
import inspect,hashlib,json,zipfile,io,datetime
from pathlib import Path
Fbase=Path('/content/drive/MyDrive/avito/ad-creative')
Fout=Fbase/'phase_3_16'
Fout.mkdir(parents=True,exist_ok=True)
Ffinal=Fout/'Avito_Final_316.zip'
assert not Ffinal.exists()
Fseal=Fbase/'phase_3_15'/'Avito_315_20261215_164412_221918Z.zip'
Fhash=lambda b:hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(Fseal) as z:
    Fman=json.loads(z.read('manifest.json'))
    Fids=z.read('private/test_ids.csv')
    Fcode=z.read('scoring.py')
    assert Fhash(Fids)==Fman['test_ids'] and Fhash(Fcode)==Fman['source']
    assert Fhash(z.read('protocol.txt'))==Fman['plan']=='a6cad3ded82938dde84a9fcbb02d8cb8989c1382934e57f6062c3b8f52bbeb2d'
Fseeds=[42,17,73,101,202]
assert torch.equal(Btrain,torch.from_numpy(np.flatnonzero(tr))) and torch.equal(Bval,torch.from_numpy(np.flatnonzero(va)))
assert len(Btrain)==196984 and len(Bval)==39435 and np.allclose(By.numpy(),y)
assert Bcfg['epochs']==8 and Bcfg['batch']==1024 and Bcfg['lr']==.001 and Bcfg['dropout']==.25
torch.set_num_threads(2)
Fcp=Fout/'checkpoints'
Fcp.mkdir(exist_ok=True)
def Freplay(seed,arm,reference):
    dest=Fcp/f'{seed}_{arm}.pt'
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed)
    net=BNet(arm)
    if dest.exists():
        net.load_state_dict(torch.load(dest,map_location='cpu',weights_only=True))
    else:
        opt=torch.optim.AdamW(net.parameters(),lr=Bcfg['lr'],weight_decay=.01)
        for epoch in range(Bcfg['epochs']):
            net.train()
            for j in Btrain[torch.randperm(len(Btrain),generator=rng)].split(Bcfg['batch']):
                opt.zero_grad(set_to_none=True)
                loss=(net(j)-By[j]).square().mean()
                loss.backward()
                opt.step()
            if epoch==3:print(seed,arm,'halfway',flush=True)
    net.eval()
    with torch.inference_mode():pr=torch.cat([net(j) for j in Bval.split(1024)]).numpy()
    diff=float(np.max(np.abs(pr-reference)))
    print(seed,arm,'max validation difference',diff,flush=True)
    assert diff<1e-6 and np.isfinite(pr).all()
    if not dest.exists():
        tmp=dest.with_suffix('.tmp')
        torch.save(net.state_dict(),tmp)
        tmp.replace(dest)
    return diff
Fdiff={}
with zipfile.ZipFile(Fbase/'phase_3_7'/Fman['inputs'][1]) as z:
    for seed in Fseeds:
        ref=pd.read_csv(z.open(f'private/seed_{seed}.csv'),dtype={'item_id':str},float_precision='round_trip')
        assert np.array_equal(ref.item_id,df.item_id[va]) and np.allclose(ref.target,y[va],rtol=0,atol=1e-12)
        for arm,k in [('MTP','no_CLIP'),('MTPI','always')]:
            Fdiff[f'{seed}_{arm}']=Freplay(seed,arm,ref[k].to_numpy())
print('All ten validation predictions verified')

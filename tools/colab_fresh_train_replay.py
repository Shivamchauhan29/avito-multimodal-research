# Fresh training replay, development partitions only. Never load existing model weights.
import json, zipfile, hashlib, datetime, time, ast
from pathlib import Path
import pandas as pd, numpy as np
rbase=Path('/content/drive/MyDrive/avito/ad-creative')
locked=rbase/'phase_3_16/Avito_316_locked.zip'
with zipfile.ZipFile(locked) as z:
    manifest=json.loads(z.read('manifest.json'))
    raw=z.read('prep316.py')
    assert hashlib.sha256(raw).hexdigest()==manifest['sha256']['prep316.py']
# Execute the exact archived preprocessing into an independent namespace; all fitting
# and arrays in prep316 are restricted to train and validation.
ns={}
exec(compile(raw,'archived_prep316.py','exec'),ns)
torch=ns['torch']
Btrain,Bval,By,BNet,Bcfg=(ns[k] for k in ['Btrain','Bval','By','BNet','Bcfg'])
assert len(Btrain)==196984 and len(Bval)==39435
assert Bcfg['epochs']==8 and Bcfg['batch']==1024 and Bcfg['lr']==.001 and Bcfg['dropout']==.25
print('Prepared development rows:',len(Btrain),len(Bval),'runtime:',Bcfg['versions'],flush=True)
out=rbase/'reproducibility'/('training_replay_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
out.mkdir(parents=True,exist_ok=False)
report={'scope':'fresh refits using frozen cached embeddings; validation only, no holdout score','versions':Bcfg['versions'],'seed_results':[],'status':'running'}
def save_progress():
    tmp=out/'report.tmp'
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(out/'training_replay.json')
save_progress()
source=rbase/'phase_3_7'/manifest['protocol']['inputs'][1]
with zipfile.ZipFile(source) as z:
    for seed in [42,17,73,101,202]:
        reference=pd.read_csv(z.open(f'private/seed_{seed}.csv'),dtype={'item_id':str},float_precision='round_trip')
        assert np.array_equal(reference.item_id,ns['df'].item_id[ns['va']])
        assert np.allclose(reference.target,ns['y'][ns['va']],rtol=0,atol=1e-12)
        for arm,col in [('MTP','no_CLIP'),('MTPI','always')]:
            start=time.monotonic()
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(seed)
            net=BNet(arm)
            opt=torch.optim.AdamW(net.parameters(),lr=Bcfg['lr'],weight_decay=.01)
            for epoch in range(Bcfg['epochs']):
                net.train()
                for j in Btrain[torch.randperm(len(Btrain),generator=rng)].split(Bcfg['batch']):
                    opt.zero_grad(set_to_none=True)
                    loss=(net(j)-By[j]).square().mean()
                    loss.backward()
                    opt.step()
                if epoch==3: print(seed,arm,'halfway',flush=True)
            net.eval()
            with torch.inference_mode(): pr=torch.cat([net(j) for j in Bval.split(1024)]).numpy()
            ref=reference[col].to_numpy()
            diff=float(np.max(np.abs(pr-ref)))
            result=dict(seed=seed,arm=arm,max_abs_difference=diff,rmse=float(np.sqrt(np.mean((pr-reference.target)**2))),reference_rmse=float(np.sqrt(np.mean((ref-reference.target)**2))),passed=bool(np.isfinite(pr).all() and diff<1e-6),seconds=round(time.monotonic()-start,2))
            report['seed_results'].append(result)
            save_progress()
            print('REFIT',result,flush=True)
            del net,opt,pr
report['status']='passed' if all(r['passed'] for r in report['seed_results']) and len(report['seed_results'])==10 else 'mismatch'
save_progress()
print('TRAINING REPLAY',report['status'],len(report['seed_results']), 'report:',out.name,flush=True)

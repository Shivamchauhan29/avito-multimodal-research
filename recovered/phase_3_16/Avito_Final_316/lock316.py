# Seal predictions and scoring implementation before accessing any holdout labels.
Flock=Fout/'Avito_316_locked.zip'
def Fseal_predictions():
    assert not Ffinal.exists()
    assert len(Ftest)==41747 and Ftest.item_id.is_unique and Ftest.item_id.to_csv(index=False).encode()==Fids
    assert len(Fdiff)==10 and max(Fdiff.values())<1e-6
    assert Fdetails['max_error']<1e-6
    assert np.isfinite(Ftest[['no_clip','clip','fixed','context']].to_numpy()).all()
    assert Ftest[['no_clip','clip','fixed','context']].apply(lambda c:c.between(0,1)).all().all()
    assert all(Ftest[k].isin(['True','False']).all() for k in ['seller_seen_train','possible_repeat_earlier','exact_earlier'])
    raw=Ftest.to_csv(index=False).encode()
    payload={'private/predictions.csv':raw,'private/test_ids.csv':Fids,'protocol_scoring.py':Fcode}
    for key,code in Fsources.items():payload[key]=code.encode()
    weights={f.name:Fhash(f.read_bytes()) for f in sorted(Fcp.glob('*.pt'))}
    assert len(weights)==10
    manifest=dict(sha256={k:Fhash(v) for k,v in payload.items()},weights=weights,validation_errors=Fdiff,secondary=Fdetails,protocol=Fman,rows=len(Ftest),seeds=Fseeds,stamp=[(Fbase.parent/'train.csv').stat().st_size,(Fbase.parent/'train.csv').stat().st_mtime_ns])
    if Flock.exists():
        with zipfile.ZipFile(Flock) as z:assert json.loads(z.read('manifest.json'))==manifest
    else:
        tmp=Flock.with_suffix('.part')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for k,v in payload.items():z.writestr(k,v)
            z.writestr('manifest.json',json.dumps(manifest,indent=2))
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        tmp.replace(Flock)
    return Fhash(Flock.read_bytes())
Fcommit=Fseal_predictions()
print('Locked 41747 predictions. SHA-256',Fcommit)

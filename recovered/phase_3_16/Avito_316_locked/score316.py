# Execute once only after the archive has been checked.
def Fscore_once():
    assert not Ffinal.exists() and Fhash(Flock.read_bytes())==Fcommit
    with zipfile.ZipFile(Flock) as z:
        manifest=json.loads(z.read('manifest.json'))
        for k,h in manifest['sha256'].items():assert Fhash(z.read(k))==h
        assert z.read('score316.py')==Fsources['score316.py'].encode()
        assert z.read('protocol_scoring.py')==Fcode
        data=pd.read_csv(z.open('private/predictions.csv'),dtype={'item_id':str,'user_id':str,'seller_seen_train':str,'exact_earlier':str,'possible_repeat_earlier':str},float_precision='round_trip')
        assert data.item_id.to_csv(index=False).encode()==Fids
    assert data.item_id.is_unique and len(data)==41747
    assert manifest['protocol']==Fman
    path=Fbase.parent/'train.csv'
    assert [path.stat().st_size,path.stat().st_mtime_ns]==manifest['stamp']
    started=Fout/'test_scoring_started.json'
    with started.open('x') as log:json.dump(dict(locked=Fcommit,started=datetime.datetime.now(datetime.timezone.utc).isoformat()),log)
    wanted=set(data.item_id)
    labels=pd.concat([c.loc[c.item_id.isin(wanted)] for c in pd.read_csv(path,usecols=['item_id','deal_probability'],dtype=str,chunksize=50000)]).set_index('item_id',verify_integrity=True)
    data['target']=labels.loc[data.item_id,'deal_probability'].to_numpy(dtype=float)
    results=score(data,[('no_clip','clip'),('fixed','context')])
    assert len(results)==8
    tmp=Ffinal.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('results.csv',results.to_csv(index=False))
        z.writestr('manifest.json',json.dumps(dict(locked=Fcommit,pretest=manifest),indent=2))
        z.writestr('private/scored_predictions.csv',data.to_csv(index=False))
        z.writestr('protocol.txt',protocol)
        for k,v in Fsources.items():z.writestr(k,v)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(Ffinal)
    print('Verified',Ffinal)
    print(results.round(7).to_string(index=False))
    return results
Fresults=Fscore_once()

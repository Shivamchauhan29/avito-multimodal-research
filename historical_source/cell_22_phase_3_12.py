# Validation audit only. No test labels.
def audit312():
    from sklearn.metrics import roc_auc_score
    assert np.array_equal(Bids,df.item_id[va]) and np.array_equal(Bids,dev.item_id[va])
    flags=Bpred[['seller_seen_train','possible_repeat_earlier','exact_earlier']]
    assert flags.isin(['True','False']).all().all()
    clean=(flags=='False').all(axis=1).to_numpy()
    seller=pd.factorize(Bseller.loc[Bids])[0]
    target=y[va]
    rows=[]
    for name,mask in [('all',np.ones(len(target),bool)),('joint',clean)]+[(date,clean&(df.activation_date[va].to_numpy()==date)) for date in ['2017-03-25','2017-03-26']]:
        def metric(k):
            e=(P38[k].to_numpy()[mask]-target[mask])**2
            r=np.sqrt(e.mean())
            return r,np.bincount(seller[mask],weights=(e-r*r)/(2*r*len(e)))
        for base,full in [('no_clip','clip'),('fixed','context')]:
            a,h=metric(base)
            b,f=metric(full)
            w=1.96*np.linalg.norm(h-f)
            rows.append([name,full,int(mask.sum()),a,b,a-b,a-b-w,a-b+w])
    res=pd.DataFrame(rows,columns=['set','added','n','base','full','gain','low','high'])
    print(res.round(6).to_string(index=False))
    check=[]
    for m,o in results37:
        u=o.no_CLIP.to_numpy()
        v=o.always.to_numpy()
        win=abs(target-v)<abs(target-u)
        check.append([m['seed'],m['auc_after'],roc_auc_score(win,u-v),roc_auc_score(win,u>v),np.mean(target==0)])
    auc=pd.DataFrame(check,columns=['seed','learned','lower_score_gap','lower_score_direction','zero_share'])
    print(auc.mean().round(5).to_dict())
    folder=root/'ad-creative'/'phase_3_12'
    folder.mkdir(parents=True,exist_ok=True)
    name='Reviewer_checks_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')+'.zip'
    tmp=folder/(name+'.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('joint_filter.csv',res.to_csv(index=False))
        z.writestr('auc_controls.csv',auc.to_csv(index=False))
        z.writestr('notes.txt','Validation only. Joint excludes sellers seen in training and flagged repeated images. Pointwise paired seller-cluster delta intervals conditional on fitted ensemble. AUC controls rank CLIP wins using only the difference or ordering of predictions.')
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(folder/name)
    print('Verified',name)
audit312()
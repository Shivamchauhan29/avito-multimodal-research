"""Unit checks on synthetic rows. Never reads real holdout labels or predictions."""
from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from numpy.testing import assert_allclose

root = Path(__file__).resolve().parents[1]
file = root / 'recovered/phase_3_16/Avito_316_locked/protocol_scoring.py'
tree = ast.parse(file.read_text())
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'score')
scope = {'np': np, 'pd': pd}
exec(compile(ast.Module(body=[fn], type_ignores=[]), str(file), 'exec'), scope)
score = scope['score']
data = pd.DataFrame(dict(
    item_id=list('abcdefghi'), user_id=list('aabbccdde'),
    target=[0., .1, .3, 0., .7, .8, 0., .2, .4],
    baseline=[.15,.3,.5,.2,.3,.4,.15,.3,.5],
    clip=[.1,.2,.4,.1,.5,.6,.2,.25,.35],
    seller_seen_train=['True']+['False']*8,
    exact_earlier=['False','True']+['False']*7,
    possible_repeat_earlier=['False','False','True']+['False']*6))
result = score(data, [('baseline','clip')])
assert result.n.tolist() == [9,6,3,6]
for r in result.itertuples():
    mask = {'all':data.target.ge(0), 'joint':data[['seller_seen_train','possible_repeat_earlier','exact_earlier']].eq('False').all(axis=1), 'zero':data.target.eq(0), 'positive':data.target.gt(0)}[r.group]
    d = data[mask]
    vals = [np.sqrt(mean_squared_error(d.target,d[c])) for c in ['baseline','clip']]
    assert_allclose([r.base_rmse,r.rmse], vals)
    assert_allclose(r.gain, vals[0]-vals[1])
    assert_allclose([r.base_mae,r.mae], [mean_absolute_error(d.target,d[c]) for c in ['baseline','clip']])
    if d.target.nunique()>1:
        assert_allclose([r.base_r2,r.r2], [r2_score(d.target,d[c]) for c in ['baseline','clip']])
    else:
        assert np.isnan(r.base_r2) and np.isnan(r.r2)
    # Independent groupby calculation of paired seller delta uncertainty.
    a=((d.baseline-d.target)**2-vals[0]**2)/(2*vals[0]*len(d))
    b=((d['clip']-d.target)**2-vals[1]**2)/(2*vals[1]*len(d))
    width=1.96*np.sqrt(((a-b).groupby(d.user_id).sum()**2).sum())
    assert_allclose([r.low,r.high],[r.gain-width,r.gain+width])
for column,value in [('item_id','a'),('target',1.5),('seller_seen_train','invalid')]:
    bad=data.copy();bad.loc[1,column]=value
    try:score(bad,[('baseline','clip')])
    except AssertionError:pass
    else:raise AssertionError('Invalid input accepted: '+column)
print('PASS: original frozen scoring function; 4 subgroup masks, RMSE, MAE, R², clustered intervals, 3 guard checks (synthetic).')

p=next((root/'recovered/phase_3_7').glob('*/summary.json'))
summary=json.loads(p.read_text())
table=pd.read_csv(p.parent/'scores.csv')
assert table.seed.tolist()==summary['seeds']
assert_allclose(table.fixed-table.after_CLIP_soft,table.gain)
assert_allclose([table.gain.mean(),table.gain.std(),int((table.gain>0).sum())],
                [summary['gain_mean'],summary['gain_sd'],summary['wins']])
print('PASS: Phase 3.7 archived five-seed gain, mean, SD and wins.')

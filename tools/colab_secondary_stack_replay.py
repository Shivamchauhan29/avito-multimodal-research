# Refit selected secondary stack using cached early and validation predictions only.
import ast, json, zipfile, hashlib, datetime, pathlib
import numpy as np, pandas as pd
base=pathlib.Path('/content/drive/MyDrive/avito/ad-creative')
lock=base/'phase_3_16/Avito_316_locked.zip'
with zipfile.ZipFile(lock) as z:
 m=json.loads(z.read('manifest.json')); raw=z.read('stack316.py')
assert hashlib.sha256(raw).hexdigest()==m['sha256']['stack316.py']
# Only call the archived function, excluding the holdout feature construction/estimation.
src=raw.decode()
hold_line="    hold=features(Foutputs['MTP'],Foutputs['MTPI'],Fdata,Fq,Fdata.words.to_numpy())"
assert src.count(hold_line)==1 and src.count('return estimate(hold),')==1
src=src.replace(hold_line,'').replace('return estimate(hold),','return estimate(valid),')
tree=ast.parse(src)
tree.body=[n for n in tree.body if isinstance(n,(ast.Import, ast.ImportFrom, ast.FunctionDef))]
# Reuse the already-verified development-only preprocessing from the fresh refit.
scope=dict(ns)
scope.update(Fbase=base,Fman=m['protocol'],Fhash=lambda x:hashlib.sha256(x).hexdigest(),Fseeds=m['seeds'])
def has_cache(cfg):
 return all((base/'phase_3_7'/'checkpoints'/(scope['Fhash'](str([cfg,k,True,a,'v1']).encode())[:20]+'.npz')).exists() for k in m['seeds'] for a in ['MTP','MTPI'])
if not has_cache(scope['Bcfg']):
 with zipfile.ZipFile(base/'phase_3_7'/m['protocol']['inputs'][1]) as z:
  cfg=json.loads(z.read('summary.json'))['base_config']
 assert has_cache(cfg),'Historical early predictions unavailable'
 scope['Bcfg']=cfg
exec(compile(tree,'validation_only_stack316.py','exec'),scope)
pred,details=scope['Fstack']()
assert len(pred)==39435
report_stack={'scope':'fresh secondary LightGBM fit; archived early base predictions and validation base predictions; no holdout score','source_sha256':m['sha256']['stack316.py'],'validation_rows':len(pred),'details':details,'status':'passed'}
outpath=base/'reproducibility'/'historical_original_source'/'avito_secondary_stack_replay.json'
outpath.write_text(json.dumps(report_stack,indent=2))
print('STACKREPORT',json.dumps(report_stack))

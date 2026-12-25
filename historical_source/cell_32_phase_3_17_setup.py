from pathlib import Path as RPath
Rbase=RPath('/content/drive/MyDrive/avito/ad-creative')
print('CHECK317',Rbase.exists(),[k for k in ['Ffeatureset','Ftest','Fdata','Fcp','df','BNet','Ffinal','Fseeds','Fresults'] if k in globals()],[p.name for p in Rbase.glob('phase_3_16/**/*.zip')])
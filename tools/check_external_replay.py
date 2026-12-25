"""Compare isolated replay CSVs with the original historical aggregate files."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('replay_directory',type=Path)
args=parser.parse_args()
expected=Path(__file__).resolve().parents[1]/'results/external'
files=sorted(args.replay_directory.glob('PetFinder*csv'))
assert len(files)==4, 'Both PetFinder experiments and their swap outputs required'
for actual in files:
    original=expected/actual.name
    a,b=pd.read_csv(actual),pd.read_csv(original)
    assert a.shape==b.shape
    assert a.columns.equals(b.columns)
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]):
            np.testing.assert_allclose(a[c],b[c],rtol=0,atol=1e-10,equal_nan=True)
        else:
            pd.testing.assert_series_equal(a[c],b[c])
    assert actual.read_bytes()==original.read_bytes(), actual.name+' differs at byte level'
    print('PASS byte-identical:',actual.name,hashlib.sha256(actual.read_bytes()).hexdigest())

for name in ('Joongna_pilot_results.csv','Joongna_pilot_swaps.csv'):
    actual=args.replay_directory/name
    if not actual.exists():
        print('Joongna replay not supplied:',name)
        continue
    original=expected/name
    assert actual.read_bytes()==original.read_bytes(), name+' differs at byte level'
    print('PASS byte-identical:',name,hashlib.sha256(actual.read_bytes()).hexdigest())

import pandas as pd,numpy as np,onnxruntime as ort
from tokenizers import Tokenizer
t=Tokenizer.from_file('tokenizer.json')
t.enable_truncation(max_length=128)
t.enable_padding(pad_id=1,pad_token='<pad>')
o=ort.SessionOptions();o.intra_op_num_threads=3
s=ort.InferenceSession('text.onnx',o,providers=['CPUExecutionProvider'])
print([(a.name,a.shape) for a in s.get_inputs()+s.get_outputs()],flush=True)
df=pd.read_parquet('full.parquet')
texts=(df.Name.fillna('')+' '+df.Description.fillna('')).str.strip()
order=np.argsort(texts.str.len().to_numpy(),kind='stable')
E=np.zeros((len(df),384),float)
for i in range(0,len(order),32):
 ids=order[i:i+32]
 a=t.encode_batch(texts.iloc[ids].tolist())
 inputs={'input_ids':np.array([v.ids for v in a],np.int64),'attention_mask':np.array([v.attention_mask for v in a],np.int64),'token_type_ids':np.array([v.type_ids for v in a],np.int64)}
 x=s.run(None,{k.name:inputs[k.name] for k in s.get_inputs()})[0]
 m=inputs['attention_mask'][:,:,None]
 r=(x*m).sum(1)/m.sum(1)
 E[ids]=r/np.linalg.norm(r,axis=1,keepdims=True)
 if i%1600==0:print(i,flush=True)
E[texts.eq('')]=0
assert np.isfinite(E).all()
np.savez('lang.npz',E=E,ids=df['Pet Image'].str.slice(7,16).to_numpy(str))

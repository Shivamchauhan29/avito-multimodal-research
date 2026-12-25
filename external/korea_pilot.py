from pathlib import Path
import pandas as pd,numpy as np,hashlib,onnxruntime as ort
from PIL import Image,ImageOps
from tokenizers import Tokenizer
from evaluate import experiment
pool=pd.read_csv('text.csv').drop_duplicates('product_num').sample(160,random_state=42)
pool['ok']=pool.product_num.map(lambda x:Path('photos',str(x)+'.jpg').exists())
print(pd.crosstab(pool.label,pool.ok))
d=pool[pool.ok].dropna(subset=['Seller Name']).reset_index(drop=True)
batch=[];hs=[];q=[]
for n in d.product_num:
 im=ImageOps.exif_transpose(Image.open(Path('photos',str(n)+'.jpg'))).convert('RGB')
 hs.append(hashlib.sha256(im.tobytes()).hexdigest())
 w,h=im.size
 im=im.resize((int(224*w/min(w,h)),int(224*h/min(w,h))),Image.Resampling.BICUBIC)
 x,y=(im.width-224)//2,(im.height-224)//2
 im=im.crop((x,y,x+224,y+224))
 g=np.asarray(im.convert('L'),float)
 q.append([np.log(w),np.log(h),g.mean(),g.std(),sum(np.abs(np.diff(g,axis=i)).mean() for i in [0,1])/2])
 batch.append(((np.asarray(im)/255-[.48145466,.4578275,.40821073])/[.26862954,.26130258,.27577711]).transpose(2,0,1))
o=ort.SessionOptions();o.intra_op_num_threads=2
s=ort.InferenceSession('clip.onnx',o,providers=['CPUExecutionProvider'])
V=np.vstack([s.run(None,{'pixel_values':np.array(batch[i:i+12],np.float32)})[0] for i in range(0,len(d),12)])
V=V/np.linalg.norm(V,axis=1,keepdims=True)
t=Tokenizer.from_file('tokenizer.json')
t.enable_truncation(max_length=128)
t.enable_padding(pad_id=1,pad_token='<pad>')
txt=(d.Title.fillna('')+' '+d['Product Info'].fillna('')).str.replace('판매완료|판매 완료|거래완료|거래 완료|미판매|판매됨|sold out|sold',' ',case=False,regex=True)
s=ort.InferenceSession('text.onnx',o,providers=['CPUExecutionProvider'])
E=[]
for i in range(0,len(d),16):
 a=t.encode_batch(txt.iloc[i:i+16].tolist())
 m=np.array([v.attention_mask for v in a],np.int64)
 x=s.run(None,dict(input_ids=np.array([v.ids for v in a],np.int64),attention_mask=m,token_type_ids=np.zeros_like(m)))[0]
 r=(x*m[:,:,None]).sum(1)/m.sum(1)[:,None]
 E.extend(r/np.linalg.norm(r,axis=1,keepdims=True))
keep=~pd.Series(hs).duplicated().to_numpy()
d=d.loc[keep].reset_index(drop=True)
cat=d[['Status','Transaction Method','Delivery','Safe Transaction','c2','c3','c4']].fillna('')
num=np.column_stack([np.log1p(pd.to_numeric(d.Price.str.replace(r'\D','',regex=True),errors='coerce').fillna(0)),np.array(q)[keep]])
g=d['Seller Name'].values
y=d.label.eq('판매').to_numpy(int)
print('usable, sellers, sold',len(d),len(set(g)),y.sum())
assert min(np.bincount(y))>=5
experiment('Joongna_pilot',d,y,g,num,cat,np.array(E)[keep],V[keep],d[['image']])

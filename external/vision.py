import pandas as pd,numpy as np,io,zipfile,hashlib,onnxruntime as ort
from PIL import Image, ImageOps
archives=[zipfile.ZipFile('f%d.zip'%i) for i in range(3)]
lookup={k:z for z in archives for k in z.namelist()}
df=pd.read_parquet('full.parquet')
df['Images']=df['Pet Image']
df['PetID']=df.Images.str.slice(7,16)
assert df.PetID.is_unique and len(df)==14652
o=ort.SessionOptions();o.intra_op_num_threads=4
s=ort.InferenceSession('clip.onnx',o,providers=['CPUExecutionProvider'])
emb=[];q=[];hs=[]
for start in range(0,len(df),12):
 batch=[]
 for row in df.iloc[start:start+12].itertuples():
  assert row.Images=='images/'+row.PetID+'-1.jpg'
  raw=lookup[row.Images].read(row.Images)
  im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
  hs.append(hashlib.sha256(im.tobytes()).hexdigest())
  w,h=im.size
  im=im.resize((int(224*w/min(w,h)),int(224*h/min(w,h))),Image.Resampling.BICUBIC)
  x,y=(im.width-224)//2,(im.height-224)//2
  im=im.crop((x,y,x+224,y+224))
  g=np.asarray(im.convert('L'),float)
  q.append([np.log(w),np.log(h),g.mean(),g.std(),sum(np.abs(np.diff(g,axis=i)).mean() for i in [0,1])/2])
  batch.append(((np.asarray(im)/255-[.48145466,.4578275,.40821073])/[.26862954,.26130258,.27577711]).transpose(2,0,1))
 emb.extend(s.run(None,{'pixel_values':np.array(batch,np.float32)})[0])
 if start%600==0:print(start,flush=True)
e=np.array(emb);e=e/np.linalg.norm(e,axis=1,keepdims=True)
assert e.shape==(14652,512) and np.isfinite(e).all()
np.savez('full.npz',q=q,h=hs,e=e,ids=df.PetID.to_numpy(str))
print(len(set(hs)),len(df))

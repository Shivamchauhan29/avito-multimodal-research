import pandas as pd,numpy as np
from scipy.sparse import hstack
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score,brier_score_loss
d=pd.read_csv('text.csv')
assert d.groupby('product_num').label.nunique().max()==1
d=d.drop_duplicates('product_num').dropna(subset=['Seller Name']).reset_index(drop=True)
g=d['Seller Name'].values
y=d.label.eq('판매').astype(int).values
txt=(d.Title.fillna('')+' '+d['Product Info'].fillna('')).str.replace('판매완료|판매 완료|거래완료|거래 완료|미판매|판매됨|sold out|sold',' ',case=False,regex=True)
cat=d[['Status','Transaction Method','Delivery','Safe Transaction','c2','c3','c4']].fillna('')
num=np.log1p(pd.to_numeric(d.Price.str.replace(r'\D','',regex=True),errors='coerce').fillna(0).to_numpy()[:,None])
p=np.zeros(len(d));ref=p.copy()
for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(txt,y,g):
 assert not set(g[a])&set(g[b])
 tf=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=30000,sublinear_tf=True).fit(txt[a])
 enc=OneHotEncoder(handle_unknown='ignore').fit(cat.iloc[a])
 scale=StandardScaler().fit(num[a])
 def X(i):return hstack([enc.transform(cat.iloc[i]),scale.transform(num[i]),tf.transform(txt[i])])
 p[b]=LogisticRegression(max_iter=1000).fit(X(a),y[a]).predict_proba(X(b))[:,1]
 ref[b]=y[a].mean()
print('Korea known seller names',len(d),len(set(g)),sum(y),'AUC',roc_auc_score(y,p),'Brier',brier_score_loss(y,p),'fold prior Brier',brier_score_loss(y,ref))

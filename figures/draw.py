import matplotlib.pyplot as p
from matplotlib.patches import Rectangle
p.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,ax=p.subplots(figsize=(7.2,3.9))
fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
ax.set(xlim=(0,720),ylim=(390,0));ax.axis('off')
navy='#182f46';teal='#00695f';blue='#365e89'
def tx(x,y,s,c=navy,b=False,size=10,a='left'):
 ax.text(x,y,s,va='center',ha=a,fontsize=size,color=c,weight='bold' if b else 'normal')
tx(12,19,'A    Selection of Avito listings',b=True,size=12)
for i,(label,n,drop) in enumerate([('All labelled listings',1503424,''),('With an image ID',1390836,'112,588 without an ID'),('Matched in archive',278168,'1,112,668 without a match'),('Readable photo',278166,'2 unusable matches')]):
 y=57+38*i
 tx(12,y,label,b=i==3)
 ax.add_patch(Rectangle((187,y-9),163,18,color='#e8edf0',lw=0))
 ax.add_patch(Rectangle((187,y-9),163*n/1503424,18,color=teal if i==3 else blue,lw=0))
 tx(447,y,f'{n:,}',b=True,a='right')
 tx(467,y,drop,c='#455869',size=9.4)
ax.plot([12,707],[198,198],color='#b7c5ce',lw=.85)
tx(12,222,'B    Chronological split of 278,166 retained listings',b=True,size=12)
x=12
for n,c in zip([196984,39435,41747],[navy,blue,teal]):
 w=695*n/278166
 ax.add_patch(Rectangle((x,250),w,38,color=c,ec='white',lw=1))
 tx(x+w/2,269,f'{n/278166:.1%}','white',True,10,'center');x+=w
for x,c,l,n,d in [(12,navy,'Training','196,984','15–24 Mar'),(249,blue,'Validation','39,435','25–26 Mar'),(484,teal,'Test','41,747','27 Mar–7 Apr')]:
 ax.add_patch(Rectangle((x,312),4,54,color=c,lw=0))
 tx(x+13,324,l+'  '+n,c,True,10)
 tx(x+13,353,d+' 2017')
fig.savefig('figures/avito_sample.pdf')
fig.savefig('preview.png',dpi=100)
